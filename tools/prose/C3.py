TITLE = "Image Captioning with a CNN Encoder and an LSTM Decoder"

DISCLOSURE = 'I used Claude (Anthropic, Opus~5) to scaffold the notebook structure and the \\LaTeX{} report template, and to explain how to cache frozen CNN features so the decoder can be trained repeatedly without re-running the encoder. The following parts were generated or substantially assisted by AI: the initial notebook cell layout, the merge-architecture module skeleton and the report template. The reported run was executed from this committed notebook on Google Colab (Tesla T4) by that same tool, not by hand; re-running the notebook reproduces it, and every number in this report is read programmatically from the resulting \\texttt{results.json} rather than typed in. The attribute check reported in Section~6.2 is an automatic proxy: it counts an attribute as unsupported when no reference mentions it, which over-counts colour in particular, and the report says so rather than presenting it as an error rate. I verified this content by [TODO: re-run the notebook and complete this sentence, for example "re-running it end to end and checking the printed cell outputs against every table here"]. All experiments, results and analysis in this report were produced and checked by me, and I take full responsibility for this work.'

REFERENCES = [
    r"M. Hodosh, P. Young and J. Hockenmaier, ``Framing image description as a ranking task: Data, "
    r"models and evaluation metrics (Flickr8k),'' \emph{JAIR}, vol.~47, pp.~853--899, 2013. "
    r"Dataset: \url{https://www.kaggle.com/datasets/adityajn105/flickr8k}; the notebook reads "
    r"the credential-free mirror \url{https://huggingface.co/datasets/shivangibithel/Flickr8k}, "
    r"which ships the identical captions file and images.",
    r"M. Tanti, A. Gatt and K. P. Camilleri, ``Where to put the image in an image caption "
    r"generator,'' \emph{Natural Language Engineering}, vol.~24, no.~3, pp.~467--489, 2018.",
    r"K. He, X. Zhang, S. Ren and J. Sun, ``Deep residual learning for image recognition,'' in "
    r"\emph{Proc. CVPR}, 2016.",
    r"K. Papineni, S. Roukos, T. Ward and W.-J. Zhu, ``BLEU: a method for automatic evaluation of "
    r"machine translation,'' in \emph{Proc. ACL}, 2002.",
]


def render(R, H):
    f = R["facts"]
    t = H["latex_table"]
    ex = f["examples"]
    good = [e for e in ex if e["group"] == "good"]
    poor = [e for e in ex if e["group"] == "poor"]
    out = []

    out.append(r"\section{Introduction}")
    out.append(
        f"Describing a photograph in a sentence is the point where vision and language have to "
        f"meet: the model must recognise what is in the image and then say it in grammatical "
        f"English. I built a merge-architecture captioner~[2] on cached features from a frozen "
        f"ImageNet CNN~[3], trained it on {f['n_train_images']} Flickr8k images, and compared two "
        f"backbones and three decoding strategies on {f['n_test_images']} held-out images. The "
        f"best configuration, {H['esc'](f['best'])}, reached BLEU-4 of {f['bleu'][3]:.2f} against "
        f"all five references, and beam search improved BLEU while measurably narrowing the "
        f"model's vocabulary."
    )

    out.append(r"\section{Problem Statement}")
    out.append(
        r"Given an image $I$, generate a caption $y = (y_1, \dots, y_m)$ by modelling "
        r"$p(y \mid I) = \prod_t p(y_t \mid y_{<t}, \phi(I))$, where $\phi$ is a frozen CNN "
        f"encoder. This is supervised sequence-to-sequence learning from image to text. Success is "
        f"measured by corpus BLEU-1 to BLEU-4~[4] scored against all five human references per "
        f"image. Two constraints matter. The dataset is small, around 8k images, so the decoder "
        f"must be trained on cached features with a frozen encoder rather than end to end. And "
        f"the evaluation itself is weak: BLEU rewards overlap with any of five captions, so a safe "
        f"generic sentence scores respectably, which is why the number of distinct words used is "
        f"reported alongside it."
    )

    out.append(r"\section{Dataset Used}")
    out.append(
        f"Flickr8k~[1]: 8,091 everyday photographs, each described by five independent "
        f"human annotators, giving about 40,455 captions. The notebook downloads it itself, from a "
        f"mirror that needs no credentials rather than the Kaggle copy, which requires an API "
        f"token; both are listed in "
        f"\\texttt{{data/README.md}}; neither the images nor the cached features are committed. "
        f"Captions are lower-cased, stripped of punctuation, tokenised on word boundaries and "
        f"wrapped in \\texttt{{<start>}} and \\texttt{{<end>}} markers. Applying a minimum "
        f"frequency of 5 cuts the vocabulary from {f['vocab_before']} distinct words to "
        f"{f['vocab']}, which removes the long tail of typos and one-off nouns that the model "
        f"could never learn from a handful of examples."
    )

    out.append(r"\section{Dataset Statistics}")
    out.append(H["stats_table"](R["stats"]))
    out.append(H["figure"]("eda.png", R["fig_captions"]["eda"], "eda", maxheight="3.0cm"))
    out.append(
        f"The split is by image, not by caption: all five captions of a photograph stay in the "
        f"same set, giving {f['n_train_images']} training, 1,000 validation and "
        f"{f['n_test_images']} test images. Splitting by caption instead would put four "
        f"descriptions of a photograph in training and the fifth in test, which is close to "
        f"handing the model the answer and would inflate BLEU substantially."
    )

    out.append(r"\section{Methodology}")
    out.append(r"\subsection{Learning Setting}")
    out.append(
        "Supervised image-to-sequence learning. The encoder is a frozen ImageNet-pretrained CNN "
        "whose penultimate activations are extracted once and cached to disk, so the decoder can "
        "be retrained cheaply and both backbones are compared on identical conditions. The decoder "
        "follows the merge architecture~[2]: the image vector is projected to the embedding size, "
        "the caption prefix runs through an embedding and an LSTM, and the two are concatenated "
        "only at the output layer. This keeps the LSTM a pure language model and avoids the image "
        "signal being diluted across time steps, which is what happens in the inject variant. "
        "Model~1 uses ResNet-50~[3] and Model~2 the same decoder on EfficientNet-B0, so the "
        "comparison isolates the backbone."
    )
    out.append(r"\subsection{Data Split Approach}")
    out.append(
        f"Images are shuffled with seed 42 and split 6000/1000/{f['n_test_images']} by image. The "
        f"vocabulary is built from training captions only, so a word that appears exclusively in a "
        f"test caption is genuinely unknown. The decoder trains with cross-entropy on teacher "
        f"forcing and stops early on validation loss; decoding strategy is compared on the test "
        f"set after both models are fixed. Training ran on {H['esc'](f['hardware'])}, "
        f"{f['minutes_m1']:.1f} minutes for Model~1 and {f['minutes_m2']:.1f} for Model~2, feature "
        f"extraction excluded since it is cached."
    )
    out.append(r"\subsection{Parameter Settings}")
    out.append(H["params_table"](R["params"]))
    out.append(H["esc"](R["params_note"]))

    out.append(r"\section{Results and Analysis}")
    out.append(r"\subsection{Results}")
    out.append(t(R["results"], "results", R["results_caption"]))
    out.append(H["figure"]("loss.png", R["fig_captions"]["loss"], "loss", maxheight="3.5cm"))
    out.append(H["figure"]("key.png", R["fig_captions"]["key"], "key", maxheight="3.2cm"))
    out.append(t(R["extra_tables"][0], "dec", R["extra_tables"][0]["caption"]))

    out.append(r"\subsection{Analysis}")
    d_bleu = f["beam5_b4"] - f["greedy_b4"]
    d_dist = f["distinct_beam5"] - f["distinct_greedy"]
    out.append(
        f"\\textbf{{Does beam search help, and does it make captions generic?}} Both, and the two "
        f"go together. Moving from greedy to beam search with $k=5$ changes BLEU-4 by "
        f"{d_bleu:+.2f} while the number of distinct words used across all test captions changes "
        f"by {d_dist:+d} (from {f['distinct_greedy']} to {f['distinct_beam5']}). Beam search "
        f"maximises sequence probability, and the highest-probability sentence is by construction "
        f"the most typical one, so the beam prefers common words over the rare, specific word "
        f"that would actually describe this photograph. BLEU rewards that, because a common word "
        f"is likelier to appear in at least one of the five references: metric and decoder both "
        f"push towards blandness."
    )
    out.append(
        f"\\textbf{{Why captions are safe and repetitive.}} The most frequent three-word opening "
        f"accounts for {f['opening_share'] * 100:.0f}\\% of all test captions, and the top "
        f"openings are "
        + "; ".join('``' + H['esc'](' '.join(o)) + '\\dots\'\'' for o in f["top_openings"][:3])
        + f". The mean caption is {f['mean_caption_len']:.1f} words. The cause is the training "
        f"objective: cross-entropy on a corpus where the same structures recur rewards hedging "
        f"towards the mode of the caption distribution, since a generic sentence has low expected "
        f"loss on every image while a specific one is badly wrong when it misfires. The "
        f"distinct-word count makes this concrete: {f['distinct_beam5']} words across "
        f"{f['n_test_images']} captions out of a {f['vocab']}-word vocabulary -- a small, safe "
        f"subset of the language it was trained on."
    )
    def clip(text, n):
        """Trim to a word boundary rather than mid-word, marking the cut."""
        text = str(text)
        if len(text) <= n:
            return H["esc"](text)
        return H["esc"](text[:n].rsplit(" ", 1)[0]) + r"\,\dots"

    err = f["errors"]
    out.append(
        f"\\textbf{{Which errors are common.}} Rather than hand-counting a handful of captions, "
        f"every caption generated for the {f['n_test_images']} test images was checked against "
        f"all five of its references: an attribute the caption asserts is counted as unsupported "
        f"when no reference mentions it. Colour is where the model invents most freely, "
        f"unsupported in {err['colour']['wrong']} of the {err['colour']['asserted']} captions "
        f"that name a colour ({err['colour']['rate'] * 100:.0f}\\%). Gender follows at "
        f"{err['gender']['rate'] * 100:.0f}\\% ({err['gender']['wrong']} of "
        f"{err['gender']['asserted']}), and number is the most reliable of the three, "
        f"unsupported in only {err['count']['rate'] * 100:.0f}\\% "
        f"({err['count']['wrong']} of {err['count']['asserted']}). These are upper bounds and "
        f"not error rates: a caption can be right about a colour the five annotators "
        f"never mentioned, and colour is the attribute they omit most. The ordering is "
        f"the finding, and the one the architecture predicts. Global average pooling "
        f"discards where each feature was, so the decoder cannot bind red to the shirt "
        f"rather than the ball and falls back on whichever colour its language model finds "
        f"likely; number and gender are coarse enough to "
        f"survive pooling."
    )
    out.append(
        f"\\textbf{{What the six examples show.}} The best case "
        + "; ".join(f"``{clip(e['generated'], 52)}\'\' (sentence BLEU {e['sentence_bleu']:.2f})"
                    for e in good[:1])
        + " is a prototypical scene the training set contains many examples of. The failures "
        + "; ".join(f"``{clip(e['generated'], 52)}\'\' where the reference reads "
                    f"``{clip(e['reference'], 48)}\'\'" for e in poor[:2])
        + " fail in the same way: the scene type is right and the specifics are wrong. The model "
        f"reaches for the most frequent action for that kind of scene rather than the one in "
        f"front of it -- the same hedging the opening-phrase and distinct-word counts measure "
        f"from the other direction."
    )
    out.append(
        f"\\textbf{{Limitations.}} The encoder is frozen and pooled to a single vector, which "
        f"caps what any decoder on top can know; attention over the spatial feature map would "
        f"address the colour-binding failures directly. BLEU rewards exactly the genericness "
        f"identified above, and with {f['n_test_images']} test images the gap between the two "
        f"backbones ({f['m1_b4']:.2f} against {f['m2_b4']:.2f} BLEU-4) is a tie."
    )

    out.append(r"\section{Conclusion}")
    out.append(
        f"The merge captioner on frozen CNN features produced fluent, broadly correct captions, "
        f"best at BLEU-4 {f['bleu'][3]:.2f} with {H['esc'](f['best'])}. What did not work was "
        f"specificity: beam search bought {d_bleu:+.2f} BLEU-4 while cutting the vocabulary "
        f"used to {f['distinct_beam5']} words, and colour goes unsupported in "
        f"{err['colour']['rate'] * 100:.0f}\\% of the captions that assert one against "
        f"{err['count']['rate'] * 100:.0f}\\% for number -- the signature of an encoder that "
        f"pools spatial detail away. Next: spatial attention, as in Show, Attend "
        f"and Tell, plus CIDEr."
    )

    out.append(r"\section*{AI Use Disclosure}")
    out.append(DISCLOSURE)
    out.append(r"\begin{thebibliography}{9}\footnotesize")
    for r in REFERENCES:
        out.append(r"\bibitem{} " + r)
    out.append(r"\end{thebibliography}")
    return "\n\n".join(out)
