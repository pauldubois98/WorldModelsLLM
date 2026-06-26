## Main Claude prompt used

I want to write an opinion paper on LLM vs world models.
My claim is that we can view LLMs as world models where the internal representation of the worl is just text, and they predict only one step at a time, one step being the addition of one token.

The consequence is that worls models are a generalization of LLMS.
Maybe there is a path to transition continuously from LLMs to worls models smoothly (instead of abruptly like Yann LeCun is advertising).
Predicting multiple tokens in one pass could be the first step.

Write an opinion paper with the new claims, explain them carefully with plots that you can generate yourself (with tools like mermaid diagram).
Make sure that the framing is actually new. Make a proper litterature review.

Sign the paper saying "this opinion paper was written with the help of a (natural language scpecial case) world model" :D.
In figure 3: make circles inside circles to show subsets; also add models examples (place mistral, jepa models, etc...); and plot the models as circular boxes, and keep model types as boxes.
Merge section 2 and 3

Treat the question of training: the advantage of LLM is that training can easily be done on massive amount of data (basicallly the internet).
This "easy" training is not available on the other side of the spectrum.
I do not know which section is best adpated to treat this question.
Perhaps this question should be splitted and treated in multiple sections.

Treat also the model architecture question: the advantage of text reasoning is that attention mechanism (and transformers) was thought for text, and works extremely well in practice.
It can be adapted for vision, but it was initially created for text.
Hence, maybe what remains to be found for non text-latent world models to take off could be either a new layer architecture, or an adaptation of the current transofrmer architecture.
This is speculation, there might be more needed (e.g. more data as well as a new layer architecture).
I do not know which section is best adpated to treat this question.
Perhaps this question should be splitted and treated in multiple sections.

Now update the spectrum from LLM to world model: specify how generalisation forces to shift away from "easy" training (internet data) and "performant" architecture (transformers) as we shift away from using text as a world representation.

Figure 4 is a little misleading: it feels like the OthelloGPT has 3 distinct coponents, but the figure does not explain which part of the LLM do the 3 components correspond to. Improve the figure to make it more understandable.
Improve figure 6.

Now, re-read the full paper.
I want this paper should be straight to the point.
Avoid/remove repeated arguments, make the paper stragihtforward to read.

Why do we have one section called "The Architecture Question", but no section called "The Data Question"?

Update the abstract.

Remove the hyphens in the text.
Break long sentences to multiple shorter ones.

Create a proper latex document for this article.
Make sure the bibliography is correct (check for the official .bib on internet for the cited articles).
Adapt the diagrams (using Tikz? or any tool that is appropriate).

Remove the "we" in the article. Re-write the sentences without using "we".

Write a README.md file
Merge clains 1 and 2.
