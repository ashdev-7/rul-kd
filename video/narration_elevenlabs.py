"""Narration for the ElevenLabs voice: same claims as narration.py (audited, D-058), written as natural speech.

Spelling choices for speech: "F-D-zero-zero-one" for FD001, "C-MAPS" for C-MAPSS, "L-S-T-M" for LSTM; numbers that
must be read exactly are written in words. Slide ids and sections match narration.py, so build_video.py is unchanged.
"""
from narration import SECTIONS  # noqa: F401  (same section limits)

SLIDES = [
    (1, "title",
     "Knowledge distillation for compact Transformer models of remaining useful life. Group 256, mentored by "
     "Doctor Manisha Malik."),

    (2, "hook",
     "A model one hundred and five times smaller than our Transformer came within one point four cycles of its "
     "error, and beat it on one of our three datasets. So when does a big model actually need to teach a small one?"),
    (2, "problem",
     "Here is the problem, as set out in our project proposal: optimise a Transformer model for remaining useful "
     "life, making it smaller and faster while keeping its accuracy, for resource-constrained use. Remaining useful "
     "life is the number of operating cycles an engine has left before it fails. We predict it from fourteen sensor "
     "readings in NASA's C-MAPS turbofan dataset. Knowledge distillation is the usual way to train small models: a "
     "small student learns from a large teacher. But most published distillation studies on C-MAPS compare against "
     "untuned baselines, use few runs, and rarely include controls. So it is still unclear when distillation really "
     "helps."),
    (2, "who",
     "This matters to maintenance teams who service engines based on their condition, and to sites with only a few "
     "run-to-failure histories of their own. Unplanned failures are costly and unsafe. And a wrong belief about "
     "distillation either wastes compute, or ships a weaker model."),

    (3, "challenges",
     "Our biggest technical challenge: on full data, the large teacher never beat its best student by the margin we "
     "set in advance. Six follow-up studies, including a wider search, the engine's age as an extra input, and a "
     "third dataset, did not change that. Second, the comparison had to be fair. The student trained alone got up "
     "to fifteen tuning trials, against eight for each distilled version. Third, no data leakage. Engines are split "
     "before windows are made, scaling is fitted on training engines only, and the test set is read once per "
     "experiment. On the practical side, Kaggle gave us thirty GPU hours a week. The final study alone took two "
     "thousand, eight hundred and forty-four runs, and eighteen point six GPU hours."),

    (4, "approach",
     "Our approach uses one Transformer teacher with about one hundred and three thousand weights, and four "
     "students, from about eighteen thousand down to nine hundred and eighty-five weights. The students have fewer "
     "attention heads, fewer layers, and a narrower width. Each student is trained alone, on the labels only; with "
     "output distillation, where it also copies the teacher's prediction; and with attention distillation, where it "
     "also copies the teacher's attention map."),
    (4, "architecture",
     "The key test gives each student only ten, twenty-five, or fifty percent of the training engines, while the "
     "teacher has seen all of them. Two control teachers separate the reasons: the large teacher trained on the "
     "same few engines, and a teacher of the student's own size, trained on all engines."),
    (4, "stack",
     "We built it in Python, with PyTorch, NumPy and pandas, scikit-learn for the tree baseline, Matplotlib for "
     "figures, and pytest for testing. The experiments ran on Kaggle's Tesla T4 GPUs, and everything is tracked in "
     "Git."),
    (4, "innovations",
     "Four engineering choices stand behind every number. The decision rule was written before any run. Settings "
     "were frozen and hash-checked before five paired seeds. One hundred and twenty unit tests pass on a laptop. "
     "And all one thousand, three hundred and eighty test scores were re-computed independently from the saved "
     "models, and matched. So every number we report can be reproduced from our code."),

    (5, "workflow",
     "Here is the end-to-end workflow. Each input is a window of thirty cycles across fourteen sensors. We train the "
     "teacher, then the four students. Each student is trained alone, with output distillation, with attention "
     "distillation, and with the control teachers. Finally, every model is scored on the held-out test engines for "
     "accuracy, and measured separately for size, operations, and CPU time. One pipeline and one code base produce "
     "every number we report."),

    # section 6: spoken over the replay of demo/demo.py (cues follow its printed steps)
    (6, "demo_intro",
     "Now for the live demo. We run the real trained models on the real test engines of F-D-zero-zero-one."),
    (6, "demo_step1",
     "Test engine thirty-one has eight cycles left. The teacher predicts seventeen point four, and the small student "
     "ten point three. A single engine can favour either model, so we score all one hundred test engines. The "
     "teacher's error is thirteen point seven one cycles, and the student's is sixteen point two two. Both match "
     "our stored results exactly."),
    (6, "demo_step2",
     "The teacher has about one hundred and three thousand weights, and the student just nine hundred and "
     "eighty-five. Timed live on this laptop, the student's prediction is about three times faster than the "
     "teacher's."),
    (6, "demo_step3",
     "Now the main result. This student saw only a quarter of the engines. Trained alone, its error is twenty-three "
     "point zero nine cycles. With attention distillation from the fleet-trained teacher, it drops to fifteen point "
     "six three. This is a single run; our reported results average five."),
    (6, "demo_step4",
     "Finally, our checker re-computes every number in the poster's text from the result files, and finds no "
     "problems."),

    (7, "results_full",
     "The smallest student has one hundred and five times fewer weights and one hundred times fewer operations than "
     "the teacher, and runs three point two times faster on a CPU. Averaged over five seeds, with all the training "
     "engines, the best student comes within zero point five five cycles of the teacher, or does better. So there "
     "is little left for distillation to add."),
    (7, "results_fewer",
     "With fewer engines, attention distillation from the fleet-trained teacher helped in "
     "seven, eleven, and eight of twelve cells, and none was rated as hurting. At twenty-five percent of the engines "
     "on F-D-zero-zero-one, the error fell from twenty point six two to sixteen point five nine. A teacher trained on "
     "the same few engines gave little or no gain. In practice: with full fleet data, deploy the small model "
     "directly. A site with few engines gains clearly from a fleet-trained teacher."),

    (8, "conclusion",
     "To conclude. Compression costs little accuracy on this benchmark. Distillation helps when the teacher has seen "
     "more data than the student. And claims should be tested against tuned baselines; our own L-S-T-M baseline "
     "beat our time-attention Transformer on F-D-zero-zero-one. Next, we would widen the baseline search, try our "
     "most accurate model family, add more datasets, and measure on an embedded board. We thank our mentor, Doctor "
     "Manisha Malik, the Computer Science and Engineering Department at Thapar, NASA for the C-MAPS data, and "
     "Kaggle for GPU time."),
]
