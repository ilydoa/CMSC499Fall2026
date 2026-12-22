# CMSC499Fall2026

This repository contains the project code for CMSC499 Fall 2026's AI-Mediated Discourse Project.

Folders:
**label_studio_setup**: Contains the pipeline for extracting and cleaning raw text from the K-12 Cell Policy Corpus documents (*extract_texts.py*, *strip_pdf_boilerplate.py*) and the code for setting up the Label Studio environment for the inductively-derived issue specific framing annotations (*make_label_studio_tasks.py*) The *corpus/* folder contains the raw texts (*texts/*) and the remaining Label Studio setup files.

**Experiments**: Contains the preliminary pipelines and current summarizer and LLM-annotator pipelines for the Media Frames Corpus.

*week1_frame_extraction/*: Contains the script and metrics for first experiments on frame detection in articles with GPT4o, and preliminary insights on the over-privileging of common frames / dropping of rare frames.

*summarizer_pipeline_v1/*: Contains the first version of a summarizer pipeline including extractive and LLM summary scripts, with single-step single document summaries. 

*summarizer_pipeline_v2/*: Contains the second version of a summarizer pipeline, including document sampling and multi-document extractive and LLM summary scripts, as well as the V! Llm annotator (annotations of frame sets at the document level).

*llm_annotator_span_level/*: Contains the first version of an LLM span-level annotator pipeline.
