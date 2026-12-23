"""Issue catalogue of the stage tests: code -> (title, default severity, possible causes, recommended fixes). Torch-free.

Kept apart from the detection logic (stage_issues.py) so the advice can be edited without touching any measurement.
Every cause / fix names a concrete knob, file or check of THIS repository.
"""
from __future__ import annotations

KB = {
    "NONFINITE": ("Non-finite (NaN / inf) pixels", "critical",
                  ["Motion outside the range the renderer was trained on (runaway LoRA / offset / gain).",
                   "fp16 overflow or a corrupt checkpoint."],
                  ["Check the raw motion range (qwen_avatar.diagnose_emotion) and the range guard stored in the renderer pack.",
                   "Re-run the stage from its last good checkpoint; verify the checkpoint loads and its weights are finite."]),
    "BLANK": ("Blank / contrast-less frames", "high",
              ["The renderer saturated on out-of-range motion (flat / white / black frames).",
               "A broken checkpoint or a wrong reference image."],
              ["Compare the raw motion range with the training bank (range_guard).",
               "Lower the emotion guidance / PACK_OFFSET / PACK_CLAMP, or train the renderer on a bank that covers that motion."]),
    "FROZEN": ("Frozen video / long runs of identical frames", "high",
               ["The renderer ignores the motion input (collapsed output).",
                "The motion itself is constant (adapter collapsed, clamp at its limit)."],
               ["Render the same motion with the reference renderer to see which side is frozen.",
                "Check that the motion varies (std per dimension) and that frozen buffers (motion_mean / motion_std / base_frame) "
                "were not overwritten."]),
    "DUP": ("Duplicated frames (stutter)", "medium",
            ["Frames are repeated, so the video moves in steps (frame-rate mismatch, motion held for several frames)."],
            ["Check that two motion frames per 80 ms step reach the renderer and that no hold / clamp is active."]),
    "FLICKER_ABS": ("Noise-like flicker (very rough frame-to-frame change)", "high",
                    ["The renderer output jitters independently of the motion (under-trained temporal consistency).",
                     "The motion has high-frequency noise (adapter / guidance at a high cfg)."],
                    ["Compare the roughness of the motion with that of the video: if only the video is rough, raise the temporal-pair "
                     "loss (B1_LOSS_TEMPORAL / B2_LOSS_TEMPORAL) or train longer.",
                     "If the motion itself is rough, lower the guidance (cfg) or smooth the expression offset."]),
    "FLICKER_REG": ("More flicker than the baseline", "medium",
                    ["The trained model adds frame-to-frame jitter the baseline does not have (second-difference energy up).",
                     "A later checkpoint can be noisier than an earlier one."],
                    ["Raise the temporal-pair loss weight / add temporal-consistency data; check that the best (not the last) "
                     "checkpoint was selected."]),
    "SPIKES": ("Isolated jump frames (pops)", "medium",
               ["A frame differs abruptly from its neighbours: a motion outlier or a renderer artefact at that frame."],
               ["Open the video at the listed frames; check the motion there for outliers and that the range guard is active."]),
    "VIS_LOW": ("Emotion not visible", "high",
                ["The expression change is below the visibility floor: the motion does not carry the expression, or the renderer does "
                 "not draw it (flattened to a faint whole-frame change).",
                 "Guidance / expression offset too low for this emotion."],
                ["Raise the cfg / the expression offset for this emotion and re-test; the brows / eyes / mouth numbers show which "
                 "region fails.",
                 "If the motion is fine but the render is flat, the renderer needs more steps or capacity for that region."]),
    "VIS_REG": ("Emotion less visible than the baseline", "medium",
                ["The trained model draws a weaker expression than the baseline for the same input (over-smoothing, damped regions)."],
                ["Check the per-region numbers; compare with the teacher; train longer or raise the expression / face-region loss "
                 "weights."]),
    "DISTINCT": ("Two emotions look (almost) the same", "medium",
                 ["The emotion labels are not separated enough in the motion or in the rendered pixels."],
                 ["Check the expression offsets of the two emotions (qwen_avatar.inspect_emotion_dims) and the per-emotion guidance."]),
    "IDENTICAL": ("Trained output is (almost) identical to the baseline", "high",
                  ["Training changed nothing visible: the wrong checkpoint was loaded, the LoRA / fine-tune is not applied, or the "
                   "pack / renderer file is the untrained one."],
                  ["Check the checkpoint paths and fingerprints in section 2; check that the trained weights differ from the "
                   "baseline's."]),
    "LIP_MOTIONLESS": ("Mouth does not move", "high",
                       ["The mouth region is static: the renderer ignores the mouth dimensions or the motion has no articulation."],
                       ["Render the baseline: if it moves and the trained one does not, training damped the mouth (raise the mouth / "
                        "lower-face loss weights, lower the expression offset that holds the mouth open)."]),
    "LIP_REG": ("Lip-sync worse than the baseline", "medium",
                ["The expression holds the mouth in a pose (open mouth for surprise / disgust) and damps the articulation.",
                 "A temporal lag or smoothing was introduced."],
                ["Lower the display offset (PACK_OFFSET) or the guidance; raise the lower-face / mouth loss weights; check that the "
                 "pack's clamp (PACK_CLAMP) is not flattening mouth peaks."]),
    "LIP_WEAK": ("Weak lip-sync with the speech", "medium",
                 ["The mouth movement correlates only weakly with the audio envelope (a proxy; the baseline may be weak too)."],
                 ["Compare with the baseline value in the table; if both are weak, the adapter / audio is the limit, not this stage."]),
    "LIP_LAG": ("Mouth is late / early relative to the audio", "medium",
                ["A timing offset between motion and audio (lookahead / alignment) or between the two models."],
                ["Check the lookahead and the start of the clip; compare the lag of the baseline and of the trained video."]),
    "MOVE_DAMPED": ("Facial movement damped", "medium",
                    ["The trained model moves the face less than the baseline (over-smoothing, temporal loss too strong)."],
                    ["Check the energy ratio per region; lower the temporal-loss weight or raise the motion loss; compare with the "
                     "teacher."]),
    "MOVE_AMPL": ("Facial movement amplified", "low",
                  ["The trained model moves the face more than the baseline (exaggeration or jitter)."],
                  ["Check roughness / spikes to tell exaggeration from jitter."]),
    "FACE_DEAD": ("Face almost static", "high",
                  ["Frame-to-frame change in the face box is ~0: the face does not move at all."],
                  ["See FROZEN; check that the face box fractions (--face_box) match the avatar framing."]),
    "SHARP": ("Detail lost (blur)", "medium",
              ["The trained renderer produces blurrier frames (under-trained detail, perceptual loss too weak, EMA lag)."],
              ["Train longer, check the perceptual-loss weights; compare the EMA and the raw weights."]),
    "TONE": ("Colour / brightness drift of the neutral frame", "medium",
             ["The fine-tune drifted the global colour (known for stage A: teacher tone drift).",
              "Different normalisation between the baseline and the trained renderer."],
             ["Use the teacher's tone-fix option, add an identity / colour anchor term, or lower the learning rate."]),
    "NEUTRAL_DRIFT": ("Neutral talking frames differ strongly from the baseline", "low",
                      ["The neutral row / neutral renderer output changed a lot (quality drift or an intended change)."],
                      ["Check the identity anchor and the neutral-quality gate; confirm the difference is intended."]),
    "MOTION_RANGE": ("Raw motion outside the renderer-safe range", "high",
                     ["The trained adapter produces raw motion beyond the range the renderer saw in training (runaway at a high cfg / "
                      "offset)."],
                     ["Run qwen_avatar.diagnose_emotion; lower the guidance / offset or PACK_CLAMP; do not stream this pack."]),
    "GEN_FAILED": ("Video generation failed", "high",
                   ["An exception (see detail) or GPU out-of-memory prevented this video."],
                   ["Fix the cause in the log excerpt; re-run the test cell with a smaller --seconds / --tile or on a free GPU."]),
    "LANDMARKS": ("Landmark analysis unavailable / unreliable", "info",
                  ["face-alignment is missing, or its confidence on the renders is low (a garbled face fools it)."],
                  ["Install face-alignment (scripts/prepare_emotion.sh --landmarks) or rely on the mouth-box proxy, which is used "
                   "instead."]),
}

