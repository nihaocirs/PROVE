"""Single-forward Qwen3.5-4B evaluator with a decision head and a condition head."""
import json
from pathlib import Path

import torch
from torch import nn
from data import STATUSES, VIEWS, messages


class Lite(nn.Module):
    def __init__(self, base, schema, config, checkpoint=None, balanced=False, resume=False):
        super().__init__()
        from transformers import AutoModelForImageTextToText, AutoProcessor
        from peft import LoraConfig, get_peft_model, PeftModel
        self.schema = schema
        self.config = config
        self.conditions = list(dict.fromkeys(k.split('.')[0] for k in schema['observations']))
        self.observations = list(schema['observations'])
        self.width = 2 + len(self.observations) + 18
        self.processor = AutoProcessor.from_pretrained(
            str(base), min_pixels=config['min_pixels'], max_pixels=config['max_pixels'])
        self.processor.tokenizer.padding_side = config['encoding']['padding_side']
        placement = {}
        if balanced:
            limits = {i: max(0, torch.cuda.mem_get_info(i)[0] - 2 * 1024**3)
                      for i in range(torch.cuda.device_count())}
            placement = {'device_map': 'balanced', 'max_memory': {**limits, 'cpu': '0GiB'}}
        self.backbone = AutoModelForImageTextToText.from_pretrained(str(base), dtype=torch.bfloat16, attn_implementation='sdpa', **placement)
        self.backbone.requires_grad_(False)
        ids = [self.processor.tokenizer.encode(t, add_special_tokens=False) for t in ('false', 'true')]
        if any(len(i) != 1 for i in ids):
            raise ValueError('Decision verbalizers must each be a single token')
        initial = self.backbone.get_output_embeddings().weight[[i[0] for i in ids]].detach().float().clone()
        hidden = initial.shape[1]
        if hidden != 2560 or len(self.conditions) != 10 or self.width != 64:
            raise ValueError('Expected paper architecture: hidden2560, ten conditions, width64')
        self.decision = nn.Linear(hidden, 2)
        with torch.no_grad():
            self.decision.weight.copy_(initial)
            self.decision.bias.zero_()
        self.lora_target_module_counts = {target: sum(
            name.rsplit('.', 1)[-1] == target and isinstance(module, nn.Linear)
            for name, module in self.backbone.model.language_model.named_modules())
            for target in config['lora_targets']}
        if not all(self.lora_target_module_counts.values()):
            raise ValueError('A configured attention/MLP LoRA projection is absent')
        if checkpoint:
            checkpoint = Path(checkpoint)
            saved = json.loads((checkpoint / 'metadata.json').read_text())
            if saved['conditions'] != self.conditions or saved['observations'] != self.observations or saved['statuses'] != list(STATUSES) or saved['images'] != 6:
                raise ValueError('Checkpoint schema or input layout differs')
            if saved['schema'] != schema:
                raise ValueError('Checkpoint was trained with a different condition registry')
            self.backbone.model.language_model = PeftModel.from_pretrained(
                self.backbone.model.language_model, str(checkpoint / 'adapter'), is_trainable=resume)
        else:
            self.backbone.model.language_model = get_peft_model(
                self.backbone.model.language_model,
                LoraConfig(r=config['lora_rank'], lora_alpha=config['lora_alpha'], lora_dropout=config['lora_dropout'],
                           target_modules=config['lora_targets']))
        del self.backbone.lm_head
        self.condition = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, config['condition_hidden_size']),
                                       nn.GELU(), nn.Dropout(config['condition_dropout']),
                                       nn.Linear(config['condition_hidden_size'], len(self.conditions) * self.width))
        if checkpoint:
            self.decision.load_state_dict(torch.load(checkpoint / 'decision.pt', map_location='cpu', weights_only=True))
            self.condition.load_state_dict(torch.load(checkpoint / 'condition.pt', map_location='cpu', weights_only=True))
        device = torch.device(f'cuda:{torch.cuda.current_device()}' if torch.cuda.is_available() else 'cpu')
        if not placement:
            self.backbone.to(device)
        self.decision.to(device)
        self.condition.to(device)

    def train(self, mode=True):
        super().train(mode)
        self.backbone.model.visual.eval()
        return self

    def forward(self, row):
        encoded = self.processor.apply_chat_template(
            messages(row, self.schema), tokenize=True,
            add_generation_prompt=self.config['encoding']['add_generation_prompt'],
            enable_thinking=self.config['encoding']['enable_thinking'],
            return_dict=True, return_tensors='pt').to(self.decision.weight.device)
        if encoded.image_grid_thw.shape[0] != 6 or encoded.input_ids.shape[1] > self.config['max_input_tokens']:
            raise ValueError('Expected six three-view composite images within the configured token budget')
        hidden = self.backbone.model(**encoded, use_cache=False).last_hidden_state
        positions = encoded.attention_mask.sum(-1).to(hidden.device) - 1
        feature = hidden[torch.arange(hidden.shape[0], device=hidden.device), positions].to(self.decision.weight.device).float()
        return self.decision(feature), self.condition(feature).reshape(len(self.conditions), self.width)

    def save(self, path, training_metadata):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=False)
        self.backbone.model.language_model.save_pretrained(path / 'adapter')
        torch.save(self.decision.state_dict(), path / 'decision.pt')
        torch.save(self.condition.state_dict(), path / 'condition.pt')
        metadata = {'conditions': self.conditions, 'observations': self.observations, 'statuses': list(STATUSES),
                    'images': 6, 'encoding': self.config['encoding'], 'schema': self.schema, 'config': self.config,
                    'lora_target_module_counts': self.lora_target_module_counts, 'training': training_metadata}
        (path / 'metadata.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2))

    @torch.inference_mode()
    def predict(self, row):
        binary, condition = self(row)
        probabilities = binary.softmax(-1)[0]
        if not torch.isfinite(probabilities).all() or not torch.isfinite(condition).all():
            raise ValueError('Evaluator returned non-finite scores')
        checks = []
        spec = self.schema['action_specs'][row['task']]['conditions']
        for code, item in spec.items():
            values = condition[self.conditions.index(code)]
            options = [self.observations.index(k) for k in item['allowed']]
            selected = max(options, key=lambda i: float(values[2 + i]))
            support = values[2 + len(self.observations):].sigmoid()
            evidence = [{'frame': i // 3 + 1, 'view': VIEWS[i % 3], 'score': float(p)}
                        for i, p in enumerate(support) if p >= .5]
            checks.append({'condition_code': code, 'status': STATUSES[int(values[:2].argmax())],
                           'observation_code': self.observations[selected].split('.', 1)[1], 'evidence': evidence})
        return {'episode_id': row['episode_id'], 'task': row['task'],
                'label': 'SUCCESS' if probabilities[1] >= self.config['success_threshold'] else 'FAILURE',
                'success_probability': float(probabilities[1]), 'checks': checks}
