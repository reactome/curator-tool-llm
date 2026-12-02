# What's new in Paper2Path's annotation assistant

Changes to the assistant that drafts Reactome annotations from papers (curator-tool-llm, used by the Paper2Path page of
the curator tool), newest first. Each release says what changes for curators, then, under **For administrators**, what
to do when deploying it.

## Next release

### Inferred human reactions are loaded and shown
- **Loading**: checking a mouse (or other model-organism) reaction and loading it into staged instances now also loads
  the human reaction inferred from it. Before, only the mouse reaction was loaded, and when every reaction was loaded
  the pathway arrived without its human reactions.
- **Reaction panel**: a model-organism reaction now has a section **"Human reaction inferred from it"**, with the
  human reaction's name and everything loading creates for it (human proteins, complexes, sets), under "As Reactome
  instances".
- **Reaction list**: such reactions carry a small label, e.g. **"Mouse → human"**; its tooltip names the human
  reaction.

### Accepting a suggested fix is faster
Accepting a fix or an edit (for example, setting a compartment such as "plasma membrane") now looks up identifiers again
only for what the fix changed, not for the whole annotation. On the 23-reaction mouse paper (PMID 24925320) this took
about 14 seconds and now takes about 2.

### For administrators
- Deploy both curator-tool-llm and curator-tool-frontend: the front end needs the species and inferred reaction the
  service now lists with each reaction (an older service simply shows neither).

## 2026-12-01 (deployed 2026-12-01)

Everything since the 2026-11-15 release.

### Papers about mouse and other model organisms
Until now, a paper whose experiments were in mouse was drafted as if they were human. Now, when a reaction is shown only
in a model organism (mouse, rat, zebrafish, fly, worm, yeast, ...), the draft does what Reactome curators do:
- the reaction is drafted with the **mouse proteins**, and carries the paper's quotes;
- a **human reaction** is made from it, with the human orthologs, and marked as inferred from the mouse one;
- only the human reaction is placed in the pathway.

You review and edit the mouse reaction only; the human one follows your edits. Both appear under "As Reactome
instances". A reaction with any evidence from human cells stays human, and viral proteins are handled as before.

### "Smurf1 or Smurf2" becomes one set
When the paper names molecules as alternatives ("Smurf1 or Smurf2", "Smurf1/2"), the draft now uses one **DefinedSet**
("Smurf1/2") in their place, also inside complexes ("Ptch1:Smurf1/2"), instead of listing both as if they acted
together. If Reactome already has a set with exactly those members, it is reused. If an edit later lists alternatives
separately again, an issue points it out and offers the fix.

### How each reaction was shown
For every reaction, the assistant records the cells or material, the treatments and the methods behind each quote, and
adds one sentence to the end of the reaction's summation, for example: *"Shown by co-immunoprecipitation and FRET in
MEFs and HEK293 cells, with ShhN."* Reactome has no field for experimental conditions, so they go in the summation text,
where you can edit them.

### Cell type, active unit and residue ranges
- **Cell type**: when the paper shows the reaction in a particular cell type in the organism (for example in neurons or
  hepatocytes), its molecules are given that cell type. Cell lines used as test systems (HEK293, HeLa, MEFs) are not
  cell types; they appear in the conditions sentence instead. If Reactome has no entry for the cell type yet, a new one
  is prepared from the Cell Ontology, with its name, identifier, definition and synonyms, for you to check.
- **Active unit**: when the paper says which part of a catalyst or regulator complex does the work, it is recorded.
- **Residue ranges**: proteins are recorded as their whole chain; a fragment the biology produces (a cleavage
  product) gets the residue range the paper gives.

### Better answer to "Does Reactome already have this reaction?"
The comparison with Reactome now follows the rules Reactome itself uses to tell whether two reactions are the same:
the same inputs, outputs and catalyst, down to compartments, modifications, complex parts and cell type. It used to
look only at which proteins took part, so almost every reaction involving a common protein looked "similar".
- **"Reactome appears to have this reaction already"** now means it really is the same reaction.
- **"Similar to an existing reaction"** now says what differs, for example *"PTCH1 [plasma membrane] is PTCH1 [ciliary
  membrane] in Reactome: differs in compartment"*.
- Far fewer, more useful matches: on PMID 24925320, 62 match or similar notices became 22.

### Other improvements
- New notices for a reaction that mixes mouse and human molecules, and for a human reaction backed only by mouse
  experiments.
- After you accept an edit, molecules it introduces are matched with existing Reactome entries too.
- A draft can no longer silently lose all its reactions when the language model stops early: the assistant asks
  again.
- A molecule is no longer matched with a Reactome entry of another cell type or residue range just because the names
  agree.

### Changes in the Paper2Path page
- In the reaction and entity panels, the compartment label of a set member now explains where its compartment comes
  from: *"Where the set it belongs to is (a set's members share its compartment)"*.
- In the reaction panel, the notice about an existing Reactome reaction now has a space before the reaction's name
  (*"Similar to an existing reaction: Smurf1/2 bind Ptch1"*, was *"…reaction:Smurf1/2 bind Ptch1"*).

### Good to know
- The conditions sentence and cell types are visible in the exported instances ("As Reactome instances"); the reaction
  panel does not show the summation yet.
- Annotations made before this release open as before, without the new information. They keep their old notes about
  existing Reactome reactions, except for a reaction you edit, which is compared again when you accept the edit (an
  administrator can re-check a whole annotation, see below).

### For administrators
- **No ws account is needed.** The assistant reads Reactome's comparison rules from curator-tool-ws with the login of
  the first curator who uses it after a restart, and saves them to `data/ws_defining_attributes.json`
  (`WS_DEFINITIONS_FILE`), which command-line runs read. `WS_USERNAME` / `WS_PASSWORD` are optional (a command-line
  fallback). Until a curator has used the service once, command-line runs cannot compare with Reactome and say so.
- New step with its own model role, `details` (conditions, cell type, active unit, fragments): on by default,
  `DETAILS=0` turns it off, `LLM_MODEL_DETAILS` changes its model. About $0.05 for a 23-reaction paper.
- Cell types are looked up at EBI OLS (`www.ebi.ac.uk/ols4`): the server needs outbound HTTPS to it, as it already has
  for ChEBI and GO.
- No new Python packages. Restart the service after deploying (`../manage-apps.sh stop llm` / `start llm`).
- Results saved for replay mode before this release have neither sets nor conditions; run a paper again to get them.
- Re-check an older annotation against Reactome with `POST /sessions/{id}/existing/check`.

## 2026-11-15

- **Compartments from the paper**: each molecule is placed in a compartment only where a passage of the paper says
  so, and that passage is shown as the evidence. A molecule found in two places becomes two entities. A compartment
  from general knowledge is offered as a suggested fix, never applied.
- **PubMed ID of an uploaded PDF**: the assistant finds it from the PDF's DOI or title for you to confirm, and you can
  set or change it later.
- **Reactome lookups in the chat**: ask the chat about Reactome's pathways, reactions and entities (drugs included).
- **Entities tab**: every molecule of the draft, the reactions it takes part in and the complexes or sets it belongs
  to, with its issues and suggested fixes.
- Export of the reaction network for Cytoscape.

### For administrators
- New model role `compartments` (on by default, `COMPARTMENTS=0` off), about $0.11–0.21 per paper.

## 2026-11-07

- **Direct evidence only**: for research papers, reactions supported only by cited earlier work are left out and
  listed in a notice; review articles keep them. Whether a paper is a review is taken from PubMed.
- **Every draft is checked**: reactions backed only by cited, negative, hedged or Methods-section quotes, possible
  duplicates, and a review of each reaction by the language model, including whether it is a molecular reaction at all.
- **Issues organized for decisions**: first "keep or remove this reaction?", then the issues of each reaction and
  molecule, each with its suggested fix.
- Delete an annotation, or remove a reaction directly.
- Truncated constructs, tool mutants and stand-in orthologs count as the protein they stand for.
- Viral and other non-human proteins are identified in their own species, following Reactome's conventions.
- Unresolved identifiers are flagged once instead of repeatedly.

### For administrators
- **Annotations are now kept in files** (`SESSION_STORE=file`, under `data/sessions/<user>/`) and survive restarts;
  MongoDB is optional.
- Command line: results open in Paper2Path (`--owner USER`, `scripts/import_annotation.sh`), large runs resume where
  they stopped, and spreadsheets of papers can be annotated in one go (`scripts/annotate_spreadsheet.sh`).

## 2026-11-02

- Several papers in one annotation (PubMed IDs, PDFs or both), with their reactions merged.
- Much faster: a paper now takes about 1–2 minutes instead of 5 or more.
- Reaction reviews are ranked, most urgent first.

### For administrators
- Server deployment script (`scripts/deploy.sh`) and `scripts/run_api.sh`.
- `scripts/ground_truth_eval.py` scores extraction against the reactions Reactome curated from a paper.

## 2026-10-05

First release for Paper2Path.

- Annotate a paper from its PubMed ID or a PDF: every quote is checked against the paper, identifiers are looked up,
  and the draft can be loaded into the curator tool.
- Refine the draft through the chat: changes are proposed and take effect only when you accept them; changing what a
  reaction is needs a quote from the paper.
- The chat history is kept across page reloads; the reactions can be viewed as a network.

### For administrators
- Replay mode (`SNAPSHOT_MODE=replay`) reuses saved results, for interface work without language-model calls.
- Language-model usage per step is recorded for each annotation.
