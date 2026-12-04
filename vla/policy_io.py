"""Pinned official SmolVLA model and OMX radian data mapping. No ROS imports."""

import json
from pathlib import Path

import numpy as np
import torch
from commands import JOINT_NAMES

BASE_MODEL = 'lerobot/smolvla_base'
BASE_REVISION = '5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6'
BACKBONE_MODEL = 'HuggingFaceTB/SmolVLM2-500M-Video-Instruct'
BACKBONE_REVISION = '4cde9d208e19519c36917aa170fffc7e381aa0ad'
IMAGE_KEY = 'observation.images.camera1'


def load_bundle(root):
    root = Path(root)
    manifest = json.loads((root/'omx_manifest.json').read_text())
    if (manifest.get('schema') != 'omx-lerobot-bundle-v1' or manifest.get('action_units') != 'rad'
            or manifest.get('action_semantics') != 'absolute_joint_position' or manifest.get('test_only')
            or manifest.get('joint_names') != list(JOINT_NAMES)):
        raise ValueError('Expected a non-test OMX absolute-radian LeRobot bundle')
    return manifest


def load_policy(bundle, device='cuda', checkpoint=None):
    from huggingface_hub import snapshot_download
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.policies.smolvla.processor_smolvla import make_smolvla_pre_post_processors
    from lerobot.processor import PolicyProcessorPipeline
    from lerobot.processor.converters import batch_to_transition, transition_to_batch, policy_action_to_transition, transition_to_policy_action

    manifest = load_bundle(bundle)
    if checkpoint:
        checkpoint = Path(checkpoint)
        trained = json.loads((checkpoint/'omx_policy.json').read_text())
        if (trained['bundle_source_sha256'] != manifest['source_sha256']
                or trained['train_episodes'] != manifest['splits']['train']
                or trained['validation_episodes'] != manifest['splits']['validation']):
            raise ValueError('Checkpoint normalization belongs to another source dataset')
        model_path = str(checkpoint)
    else:
        model_path = snapshot_download(BASE_MODEL, revision=BASE_REVISION)
    backbone = snapshot_download(BACKBONE_MODEL, revision=BACKBONE_REVISION,
                                 ignore_patterns=['*.safetensors', '*.bin', '*.onnx', '*.pt', '*.pth', '*.gguf'])
    config = PreTrainedConfig.from_pretrained(model_path)
    config.device, config.vlm_model_name, config.load_vlm_weights = device, backbone, False
    config.push_to_hub = False
    if checkpoint is None:
        meta = manifest['source_metadata']
        config.input_features = {
            'observation.state': PolicyFeature(type=FeatureType.STATE, shape=(6,)),
            IMAGE_KEY: PolicyFeature(type=FeatureType.VISUAL, shape=(3, meta['height'], meta['width']))}
    policy = SmolVLAPolicy.from_pretrained(model_path, config=config, strict=True).to(device).eval()
    if checkpoint:
        pre = PolicyProcessorPipeline.from_pretrained(model_path, config_filename='policy_preprocessor.json',
            overrides={'device_processor': {'device': device}, 'tokenizer_processor': {'tokenizer_name': backbone}},
            to_transition=batch_to_transition, to_output=transition_to_batch)
        post = PolicyProcessorPipeline.from_pretrained(model_path, config_filename='policy_postprocessor.json',
            to_transition=policy_action_to_transition, to_output=transition_to_policy_action)
    else:
        stats = LeRobotDatasetMetadata(repo_id=f'local/{Path(bundle).name}_train', root=Path(bundle)/'train').stats
        pre, post = make_smolvla_pre_post_processors(config, stats)
    return policy, pre, post


def observation_frame(rgb, q, instruction):
    rgb, q = np.asarray(rgb), np.asarray(q)
    if rgb.ndim != 3 or rgb.shape[-1] != 3 or rgb.dtype != np.uint8:
        raise ValueError('Expected HWC RGB uint8')
    if q.shape != (6,) or not np.isfinite(q).all():
        raise ValueError('Expected six finite radian joint positions')
    return {IMAGE_KEY: torch.from_numpy(rgb.copy()).permute(2, 0, 1).float()/255.,
            'observation.state': torch.from_numpy(q.copy()).float(), 'task': instruction}
