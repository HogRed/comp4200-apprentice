# Papers

All links were opened on 2026-12-21.

## The paper

**ClipCap: CLIP Prefix for Image Captioning.** Mokady, Hertz & Bermano. arXiv, 2021.
[arXiv](https://arxiv.org/abs/2111.09734)

Your Masterpiece builds this paper's method. A frozen CLIP image encoder turns a photo into one
vector; a small mapping network turns that vector into k vectors the width of a language model's
word vectors (the prefix, §3.1, eq. 3–4); GPT-2 reads the prefix and the caption and is trained to
predict each next caption token (eq. 5). Read §3 closely. Where your build differs: a single
linear mapper in place of ClipCap's MLP or transformer (§3.3), GPT-2 124M in place of GPT-2
large, LoRA in place of full fine-tuning, and 4,000 training photos in place of 120,000. Table 1
gives its COCO scores: CIDEr 113.08 with the transformer mapper and GPT-2 frozen, and 108.35 with
the MLP mapper and GPT-2 fine-tuned (both on the ×100 scale; see `photo_captioner/README.md`,
CIDEr-D).

## Required reading

**Learning Transferable Visual Models From Natural Language Supervision (CLIP).** Radford et al.
arXiv, 2021. [arXiv](https://arxiv.org/abs/2103.00020)

Where your image vectors come from. Read how CLIP trains an image encoder and a text encoder
together, so that a photo and its caption point the same way (the contrastive loss you met in
week 14), and the Vision Transformer it uses for images. That training is why one CLIP vector
already holds enough about a photo for a caption. The weights you load are OpenAI's release of
this paper's ViT-B/32 ([code and weights](https://github.com/openai/CLIP)).

**Deep Visual-Semantic Alignments for Generating Image Descriptions.** Karpathy & Fei-Fei.
CVPR 2015.
[CVF open access](https://openaccess.thecvf.com/content_cvpr_2015/html/Karpathy_Deep_Visual-Semantic_Alignments_2015_CVPR_paper.html) ·
[arXiv](https://arxiv.org/abs/1412.2306)

Your nearest-neighbour baseline is this paper's (§4.2): caption each test photo with a sentence
of the most similar training photo. Read §4.2 for the baseline and for how captioners were
scored; ClipCap's "Karpathy split" of COCO is from this paper too.

## Further reading and stage 3 ideas

Each of these could grow your captioner in stage 3, or is a good next project after the course.

1. **Show and Tell.** Vinyals, Toshev, Bengio & Erhan. CVPR 2015.
   [CVF open access](https://openaccess.thecvf.com/content_cvpr_2015/html/Vinyals_Show_and_Tell_2015_CVPR_paper.html) ·
   [arXiv](https://arxiv.org/abs/1411.4555)
   Beam search: keep the k best partial captions at each step, not only the single best word
   (greedy decoding is beam search with k = 1).
2. **Show, Attend and Tell.** Xu et al. ICML 2015.
   [PMLR](https://proceedings.mlr.press/v37/xuc15.html) · [arXiv](https://arxiv.org/abs/1502.03044)
   Attend over the image's regions at every word (for you, the ViT's patch vectors) in place of
   one prefix, and draw where the model looks.
3. **VQA: Visual Question Answering.** Antol, Agrawal, Lu, Mitchell, Batra, Zitnick & Parikh.
   ICCV 2015.
   [CVF open access](https://openaccess.thecvf.com/content_iccv_2015/html/Antol_VQA_Visual_Question_ICCV_2015_paper.html)
   Put a question after the prefix and train the captioner to answer it.
4. **FiLM: Visual Reasoning with a General Conditioning Layer.** Perez, Strub, de Vries, Dumoulin
   & Courville. AAAI 2018. [arXiv](https://arxiv.org/abs/1709.07871)
   Another way to join: the text scales and shifts each image feature channel.
5. **A simple neural network module for relational reasoning.** Santoro et al. NeurIPS 2017.
   [NeurIPS](https://papers.nips.cc/paper/2017/hash/e6acf4b0f69f6f6e60e9a815938aa1ff-Abstract.html) ·
   [arXiv](https://arxiv.org/abs/1706.01427)
   Score every pair of objects with the question: captions that get "left of" right.
6. **Classifier-Free Diffusion Guidance.** Ho & Salimans. 2022.
   [arXiv](https://arxiv.org/abs/2207.12598)
   The reverse direction: your weeks 4–5 diffusion model, steered by a caption.
7. **Visual Instruction Tuning (LLaVA).** Liu, Li, Wu & Lee. NeurIPS 2023.
   [arXiv](https://arxiv.org/abs/2304.08485)
   ClipCap's prefix grown up: a projector from image features into a language model trained to
   follow instructions about the image.
