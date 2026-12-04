"""Fine-tune official LeRobot SmolVLA on an OMX bundle; no hardware control."""

import argparse
import json
import math
from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data import DataLoader

from policy_io import BASE_REVISION, BACKBONE_REVISION, load_bundle, load_policy


def prepare_training_batch(preprocessor, batch, device):
    processed=preprocessor(batch)
    # LeRobot's transition converter preserves *_is_pad keys, while this
    # version's SmolVLA reads actions_id_pad. Attach the alias AFTER conversion.
    if 'action_is_pad' in batch:
        processed['actions_id_pad']=batch['action_is_pad'].to(device)
    return processed


def main():
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--steps', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=2)
    parser.add_argument('--learning_rate', type=float, default=1e-4)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--pipeline_test', action='store_true', help='Mark the output test-only; use for short connection tests')
    parser.add_argument('--validate_every', type=int, default=100)
    parser.add_argument('--validation_batches', type=int, default=0, help='0 evaluates the entire holdout; limit only for pipeline tests')
    args = parser.parse_args()
    if (min(args.steps, args.batch_size, args.validate_every) <= 0 or args.validation_batches<0
            or not math.isfinite(args.learning_rate) or args.learning_rate <= 0):
        parser.error('Training counts and learning rate must be positive and finite')
    if args.output.exists():
        parser.error('Choose a new checkpoint directory')
    manifest = load_bundle(args.bundle)
    if not args.pipeline_test and args.steps < 1000:
        parser.error('Short runs require --pipeline_test; they are not trained grasping policies')
    if args.validation_batches and not args.pipeline_test:
        parser.error('Partial validation requires --pipeline_test')
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    policy, pre, post = load_policy(args.bundle, args.device)
    delta = {'action': [i/manifest['fps'] for i in range(policy.config.chunk_size)]}
    datasets = {split: LeRobotDataset(repo_id=f'local/{args.bundle.name}_{split}', root=args.bundle/split,
                                      delta_timestamps=delta) for split in ('train', 'validation')}
    loaders = {split: DataLoader(dataset, batch_size=args.batch_size, shuffle=split=='train', num_workers=0)
               for split, dataset in datasets.items()}
    def process(batch):
        return prepare_training_batch(pre,batch,args.device)
    optimizer = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad], lr=args.learning_rate,
                                  betas=(.9,.95), weight_decay=1e-10)
    args.output.mkdir(parents=True)
    provenance = dict(schema='omx-smolvla-v1', bundle=str(args.bundle.resolve()),
        bundle_source_sha256=manifest['source_sha256'], test_only=args.pipeline_test,
        observation_domain=manifest['observation_domain'], joint_names=manifest['joint_names'],
        action_units='rad', action_semantics='absolute_joint_position', base_revision=BASE_REVISION,
        backbone_revision=BACKBONE_REVISION, seed=args.seed, steps=args.steps,
        batch_size=args.batch_size, learning_rate=args.learning_rate, physical_success_verified=False,
        robot_commands_sent=False, train_episodes=manifest['splits']['train'],
        validation_episodes=manifest['splits']['validation'])
    (args.output/'omx_policy.json').write_text(json.dumps(provenance, indent=2))
    iterator = iter(loaders['train'])
    best = float('inf')
    for step in range(1,args.steps+1):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator=iter(loaders['train']); batch=next(iterator)
        policy.train()
        optimizer.zero_grad(set_to_none=True)
        loss, _ = policy.forward(process(batch))
        if not torch.isfinite(loss):
            raise RuntimeError('Non-finite training loss')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(),10.)
        optimizer.step()
        metric=dict(step=step, train_loss=float(loss.detach()))
        if step % args.validate_every == 0 or step==args.steps:
            policy.eval()
            # Fixed validation observations and flow-matching noise make the
            # small diagnostic comparable across checkpoints; no training data.
            with torch.random.fork_rng(devices=[torch.cuda.current_device()] if args.device.startswith('cuda') else []):
                torch.manual_seed(args.seed+1)
                with torch.no_grad():
                    val_total=0.;val_count=0
                    for index,validation_batch in enumerate(loaders['validation']):
                        batch_loss,_=policy.forward(process(validation_batch))
                        size=len(validation_batch['action'])
                        val_total+=float(batch_loss)*size;val_count+=size
                        if args.validation_batches and index+1>=args.validation_batches:
                            break
                    val_loss=val_total/val_count
            metric.update(validation_loss=val_loss, validation_samples=val_count,
                          validation_scope='partial_holdout' if args.validation_batches else 'full_holdout')
            if not math.isfinite(val_loss):
                raise RuntimeError('Non-finite validation loss')
            if float(val_loss)<best:
                best=float(val_loss)
                checkpoint=args.output/'best'
                policy.save_pretrained(checkpoint)
                pre.save_pretrained(checkpoint); post.save_pretrained(checkpoint)
                (checkpoint/'omx_policy.json').write_text(json.dumps(dict(provenance,step=step),indent=2))
        with (args.output/'metrics.jsonl').open('a') as file:
            file.write(json.dumps(metric)+'\n')
        if step==1 or step%10==0 or step==args.steps:
            print(json.dumps(metric),flush=True)
    print(f'Saved {args.output}/best; test_only={args.pipeline_test}. No robot commands.',flush=True)


if __name__ == '__main__':
    main()
