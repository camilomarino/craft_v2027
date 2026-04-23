# Training Status

- [training/craft/exp/baseline/syn_train_baseline/CRAFT_clr_amp_50000.pth](/home/cmarino/craft/training/craft/exp/baseline/syn_train_baseline/CRAFT_clr_amp_50000.pth): `craft` baseline pretrained on `SynthText`.
- [training/craft/exp/baseline/icdar2015_paper_repro/CRAFT_clr_amp_3000.pth](/home/cmarino/craft/training/craft/exp/baseline/icdar2015_paper_repro/CRAFT_clr_amp_3000.pth): `craft` paper-style `ICDAR2015` fine-tuning checkpoint from the current run.
- [training/craft_modern/exp/phase2/synth_full/last_checkpoint_step900.pth](/home/cmarino/craft/training/craft_modern/exp/phase2/synth_full/last_checkpoint_step900.pth): `craft_modern` `SynthText` phase-2 checkpoint from the canonical pretraining recipe.
- [training/craft_modern/exp/phase2/synth_resume_safe/last_checkpoint.pth](/home/cmarino/craft/training/craft_modern/exp/phase2/synth_resume_safe/last_checkpoint.pth): resumable `craft_modern` checkpoint with periodic evaluation enabled.

`craft_modern` is now intended to be run through the `phase2/*` configs directly:

- `synth_smoke` and `icdar2015_smoke` are the entrypoint smoke tests.
- `synth_full` is the canonical pretraining recipe with EMA, larger effective batch, and periodic evaluation.
- `icdar2015_full` is the canonical fine-tuning recipe and uses the legacy SynthText baseline checkpoint as both init and teacher for pseudo-label generation.
- `icdar2015_full` also mixes a small SynthText minibatch into each real-data step and disables the extra blur/noise/downscale image augmentation that was hurting the fine-tune path.
