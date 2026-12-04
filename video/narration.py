"""Narration for the project video, one entry per slide, in guideline order.

Every statement follows the verified outline (decision log D-056, notes N-101): numbers are from results/ and the
live demo output (demo/demo.py). Text is written for speech: FD001 is spelled out, units are said in words.
Section limits (guideline): 1: 10 s; 2: 60-90 s; 3: 60 s; 4: 90-120 s; 5: 30-45 s; 6: 90-120 s; 7: 60 s; 8: 30-45 s.
"""

SECTIONS = {
    1: ("Project & Team Details", 0, 10),
    2: ("Problem Definition", 60, 90),
    3: ("Challenges", 50, 60),
    4: ("Proposed Solution", 90, 120),
    5: ("Workflow Diagram", 30, 45),
    6: ("Live Demo", 90, 120),
    7: ("Results & Outcomes", 50, 60),
    8: ("Conclusion", 30, 45),
}

# (section, slide id, narration)
SLIDES = [
    (1, "title",
     "Knowledge distillation for compact Transformer R U L prediction. Group 256, mentor Doctor Manisha Malik."),

    (2, "hook",
     "A model one hundred and five times smaller than our Transformer came within one point four cycles of its "
     "error, and beat it on one dataset. So when does a big model actually need to teach a small one?"),
    (2, "problem",
     "Our problem, from the project proposal: optimise a Transformer model for remaining useful life, to cut its "
     "size and inference time while keeping its accuracy, for resource-constrained use. "
     "We predict the remaining useful life of turbofan engines: the number of operating cycles left before failure, "
     "from fourteen sensor readings in NASA's C-MAPS dataset. We want small models, cheap enough to run beside the "
     "machine. Knowledge distillation, where a small student learns from a large teacher, is the usual way to train "
     "them. But most published distillation studies on C-MAPS use untuned baselines and few runs, and rarely "
     "include controls. So it is unclear when distillation actually helps."),
    (2, "who",
     "This matters to maintenance teams who service engines by their condition, and to sites that have only a few "
     "run-to-failure histories of their own. Unplanned failures are costly and unsafe, and a wrong belief about "
     "distillation wastes compute, or ships a weaker model."),

    (3, "challenges",
     "Our main technical challenge: on full data, the large teacher never beat its best student by our pre-set "
     "margin. Six follow-up studies, including a wider search, the engine's age as an input, and a third dataset, "
     "did not change that. Second, the comparison had to be fair. The student trained alone was re-tuned with up "
     "to fifteen trials, against eight for each distilled version. Third, no data leakage. Engines are split before "
     "windows are made, scaling uses training engines only, and the test set is read once per experiment. "
     "In practice, we had a thirty G P U hour weekly quota on Kaggle. The final study alone took two thousand eight "
     "hundred and forty four runs, and eighteen point six G P U hours."),

    (4, "approach",
     "Our approach uses one Transformer teacher with one hundred and three thousand weights, and four students, "
     "from eighteen thousand down to nine hundred and eighty five weights, made with fewer attention heads, fewer "
     "layers and a narrower width. Each student is trained alone, with output distillation, where it copies the "
     "teacher's prediction, and with attention distillation, where it also copies the teacher's attention map."),
    (4, "architecture",
     "The key test gives each student only ten, twenty five or fifty percent of the training engines, while the "
     "teacher has seen all of them. Two control teachers separate the reasons: the large teacher trained on the same "
     "few engines, and a teacher of the student's own size trained on all engines."),
    (4, "stack",
     "We built it in Python with PyTorch, NumPy and pandas, scikit-learn for the tree baseline, Matplotlib for "
     "figures and pytest for testing, and ran the experiments on Kaggle Tesla T4 G P Us, tracked in Git."),
    (4, "innovations",
     "Our key engineering choices: the decision rule was written before any run. Settings were frozen and "
     "hash-checked before five paired seeds. One hundred and twenty unit tests pass on a laptop. And all one "
     "thousand three hundred and eighty test scores were re-computed independently from the saved models, and "
     "matched. So every number we report can be reproduced from our code."),

    (5, "workflow",
     "Here is the end-to-end workflow. Each input is a thirty-cycle window of fourteen sensors. We train the "
     "teacher, then the four students. Each student is trained alone, with output distillation, with attention "
     "distillation, and with the control teachers. Finally, every model is scored on the held-out test engines for "
     "accuracy, and measured separately for size, operations and CPU time. One pipeline, and one code base, produces every number we report."),

    # section 6: spoken over the screen recording of demo/demo.py (cues match its pauses)
    (6, "demo_intro",
     "Now the live demo. We run the real trained models on the real test engines of F D zero zero one."),
    (6, "demo_step1",
     "Test engine thirty one has eight cycles left. The teacher predicts seventeen point four, and the small student "
     "ten point three. One engine can favour either model, so we score all one hundred test engines: the "
     "teacher's error is thirteen point seven one cycles, and the student's sixteen point two two. Both match our "
     "stored results exactly."),
    (6, "demo_step2",
     "The teacher has one hundred and three thousand weights; the student has nine hundred and eighty five. Timed "
     "live on this laptop, one prediction from the student is about three times faster than from the teacher."),
    (6, "demo_step3",
     "Now the main feature. This student saw only a quarter of the engines. Trained alone, its error is twenty three "
     "point zero nine cycles. With attention distillation from the fleet-trained teacher, it drops to fifteen point "
     "six three. This is one run; our reported results average five."),
    (6, "demo_step4",
     "Finally, our checker re-computes every number in our poster's text from the result files, and finds no "
     "problems."),

    (7, "results_full",
     "The smallest student has one hundred and five times fewer weights and one hundred "
     "times fewer operations than the teacher, and runs three point two times faster on a C P U. Averaged over five "
     "seeds, with all training engines, the best student is within zero point five five cycles of the teacher, or "
     "better, so there is little left for distillation to add."),
    (7, "results_fewer",
     "With fewer engines, attention distillation from the fleet-trained teacher helped in seven, eleven and eight "
     "of twelve cells, and none was rated as hurting. At twenty five percent of the engines, the error fell from "
     "twenty point six two to sixteen point five nine on F D zero zero one. A teacher trained on the same few "
     "engines gave little or no gain. In practice, with full fleet data, deploy the small model directly; a site with few engines gains "
     "clearly from a fleet-trained teacher."),

    (8, "conclusion",
     "Our takeaways. Compression costs little accuracy on this benchmark. Distillation helps when the teacher has "
     "seen more data than the student. And claims should be tested against tuned baselines; our own L S T M "
     "baseline beat our time-attention Transformer on F D zero zero one. Next, we would widen "
     "the baseline search, try our most accurate model family, add more datasets, and measure on an embedded board. "
     "We thank our mentor, Doctor Manisha Malik, the C S E D department at Thapar, NASA for the C-MAPS data, and "
     "Kaggle for G P U time."),
]
