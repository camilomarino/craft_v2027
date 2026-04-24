# Training Status

- [training/craft/exp/baseline/syn_train_baseline/CRAFT_clr_amp_50000.pth](/home/camilo.marino/craft/training/craft/exp/baseline/syn_train_baseline/CRAFT_clr_amp_50000.pth): `craft` baseline pretrained on `SynthText`.
- [training/craft/exp/baseline/icdar2015_paper_repro/CRAFT_clr_amp_3000.pth](/home/camilo.marino/craft/training/craft/exp/baseline/icdar2015_paper_repro/CRAFT_clr_amp_3000.pth): `craft` paper-style `ICDAR2015` fine-tuning checkpoint from the current run.
- [training/phase2/exp/synth_full/last_checkpoint_step31000.pth](/home/camilo.marino/craft/training/phase2/exp/synth_full/last_checkpoint_step31000.pth): latest stopped `phase2` SynthText checkpoint from the interrupted run.
- [training/phase2/exp/synth_full/best_checkpoint_step30000.pth](/home/camilo.marino/craft/training/phase2/exp/synth_full/best_checkpoint_step30000.pth): current best `phase2` SynthText checkpoint from that run.

To resume the stopped SynthText run, pass the checkpoint explicitly:

```bash
python -m training.phase2.train \
  --yaml=phase2/synth_full \
  --set=train.resume_checkpoint=/home/camilo.marino/craft/training/phase2/exp/synth_full/last_checkpoint.pth
```

`phase2` is now intended to be run through the `training.phase2` configs directly:

- `synth_smoke` and `icdar2015_smoke` are the entrypoint smoke tests.
- `synth_full` is the canonical pretraining recipe with EMA, larger effective batch, and periodic evaluation.
- `icdar2015_full` is the canonical fine-tuning recipe and initializes from the `phase2/synth_full` checkpoint; the pseudo-label teacher is a compatible student clone loaded from initialized EMA weights, not a separate distillation teacher.
- `icdar2015_full` mixes explicit `real_batch_size` and `synth_batch_size` minibatches on each real-data step; the teacher is used only for pseudo-label generation, not distillation.
