"""ours - the small GPT of lessons 7 to 11, copied from the lesson 11 lab so that this folder runs on its own.

What it does
    Builds our 270,976-number model again from the same token shards and the same seeds: 300 steps of pretraining, then supervised
    fine-tuning on the invented CareDesk chat examples. It is the "our model" row of every table in this lesson.
What it needs
    PyTorch and NumPy. The only change from lesson 11 is where sft.py finds the shard folder.
"""
