# By what rules are this paper's figures drawn?

> | Field | Value |
> |---|---|
> | **Purpose** | Tie figure design to published evidence rather than to taste |
> | **Date** | 2026-12-02 |
> | **Implemented by** | `paper/tools/figstyle.py` + `make_figures_v3.py` |
> | **Note** | This standard should have been written **first**. Three rounds of figures were produced before any rule existed, and all three were thrown away (section 5) |

---

## 1. Sources

| Source | What it gives |
|---|---|
Rougier, Droettboom & Bourne, *Ten Simple Rules for Better Figures*, **PLOS Comput Biol** 10(9):e1003833 (2014) | Ten rules; qualitative but precise do's and don'ts |
Jambor, *From zero to figure hero: a checklist for designing scientific data visualizations*, **arXiv:2408.16007** | An actionable checklist; test methods |
Wong, *Points of View*, **Nature Methods** (2010-2013 column series) | Colour, salience, Gestalt, typography. Warning: the PDF carries no text layer, so it **could not be read first-hand** -- used only indirectly, through Jambor |

---

## 2. Decision rules (binding for this paper)

**R1 -- Message first.** A one-sentence message is written before the figure is
built; the design follows it. The message must land "at first glance."
*(Rougier 2)*

**R2 -- Do not trust the defaults.** *"Defaults are good enough for any plot but
best for none."* Size, typeface, colour, ticks and marks are set separately for
every figure. *(Rougier 5)*

**R3 -- Colour needs a reason.** *"Is there any reason this plot is blue and not
black? If not, keep it black."* A **single** element is coloured to emphasise
it; everything else stays grey or black. *(Rougier 6)*

**R4 -- Number of colours.** The limit on visual elements is 7+-2; **colour-blind
accessibility brings that down to 4-5.** Jet/rainbow is banned (both hue and
lightness vary, which manufactures false boundaries); sequential data get a
**single hue**, diverging data two hues plus a neutral middle.
*(Jambor; Rougier 6)*

**R5 -- Encode with area, not radius.** Encoding by circle radius exaggerates
differences. Dot **area** must be proportional to the value, so
`r is proportional to sqrt(value)`. *(Rougier 7)*

**R6 -- Do not rotate text.** *"Every degree of rotation is slowing down our
reading speed."* All text stays horizontal. *(Jambor)*

**R7 -- Direct labels beat legends.** Direct data labelling is *"a secret power
to effective charts that is underused."* If the data are already labelled, the
legend is removed. *(Jambor)*

**R8 -- Remove it or mute it.** Boxes, heavy axes, dense ticks, grid lines,
plot backgrounds: remove them; if one has to stay, **mute** it (smaller point
size, grey instead of black, thin line, not bold). *(Jambor; Rougier 8)*

**R9 -- Several plots beat one complicated plot.** If there is more than one
message, use small multiples. A series drawn on the same scale and axes carries
less mental load than a single complicated plot. *(Jambor; Tufte)*

**R10 -- Alignment.** In a multi-panel figure the plots, headings and panel
letters align to a grid; in a single plot the title and axis labels are
positioned with care. *(Jambor)*

**R11 -- No misleading.** Use the simplest plot type; no pie charts and no 3D
for comparison; a truncated y axis is marked as such. *(Rougier 7)*

**R12 -- The caption is not optional.** A figure carries a caption that explains
how to read it. In this paper the caption lives in the **LaTeX caption**, not
inside the figure; the figure itself holds only the micro-labels that guide the
eye. *(Rougier 4)*

---

## 3. Acceptance tests (run for every figure)

| Test | How | Pass criterion |
|---|---|---|
**One-second test** | Ask 2-3 people unfamiliar with the figure, "where did you look first?" | The eye must go to the **main data** -- not to the legend, the brightest colour or a huge title |
**Reverse feedback** | Someone **explains** the figure back to the author, who offers no explanation and only listens | The reader must be able to extract the message unaided |
**Greyscale** | Convert the figure to grey | It must still be readable -- colour must not be the only carrying channel |
**Colour blindness** | Deuteranopia/protanopia simulation | The distinctions must be preserved |
**Contrast** | WebAIM / computation | Text >= **4.5:1** |

> **The one-second test and reverse feedback need people.** They cannot be run
> automatically in this repository; greyscale, colour blindness and contrast
> can be and are (`check_figures.py`). The human tests must be carried out by
> the team before submission -- `H1-37e`.

---

## 4. The concrete choices in this paper

| Decision | Value | Reason |
|---|---|---|
Width | IEEE single column 3.5 in, double 7.16 in | journal template |
Point size | body 8 pt, sub-label 6.6 pt, eyebrow 6.2 pt | legible at real print size |
Number of colours | **3** (ink, muted, accent) plus neutral grey | R4 (the 4-5 limit) |
Emphasis | **1 focus** per figure | R3 |
Output | PDF (vector, Type-42 embedded) plus PNG preview | the journal wants vector |
Title | **not inside** the figure | R12 |

---

## 5. The three rounds that were thrown away -- and why

| Round | What it was | Why it was dropped |
|---|---|---|
1 | matplotlib defaults | R2. "Defaults are best for no plot at all" |
2 | dark-ground plates with giant Fraunces numerals | A **presentation graphic**, not a paper figure. Journals print on white |
3 | designed but text-heavy HTML plates | A figure is something to be **seen**, not read; the paper is already text |

The shared mistake: **they were drawn before any rule was set.** That is why
this document exists.
