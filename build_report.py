"""Builds report/Technical_Report_Phishing_Detection.docx (2 pages) from the figures of the executed notebook."""
from PIL import Image
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

FIG = "report/fig/"
# Left panel only (loss curves) of the learning-curve figure
img = Image.open(FIG + "fig3_cell26.png")
img.crop((0, 0, img.width // 2, img.height)).save(FIG + "loss_curve.png")

doc = Document()
sec = doc.sections[0]
sec.page_height, sec.page_width = Cm(29.7), Cm(21.0)
sec.top_margin = sec.bottom_margin = Cm(1.6)
sec.left_margin = sec.right_margin = Cm(1.9)

normal = doc.styles["Normal"]
normal.font.name = "Calibri"
normal.font.size = Pt(10)
normal.paragraph_format.space_after = Pt(3)
normal.paragraph_format.line_spacing = 1.05
for name, size in [("Heading 1", 12), ("Heading 2", 10.5)]:
    st = doc.styles[name]
    st.font.name = "Calibri"
    st.font.size = Pt(size)
    st.font.color.rgb = RGBColor(0x1F, 0x3A, 0x5F)
    st.paragraph_format.space_before = Pt(7)
    st.paragraph_format.space_after = Pt(2)


def para(text, bold_lead=None, style=None):
    p = doc.add_paragraph(style=style)
    if bold_lead:
        p.add_run(bold_lead).bold = True
    p.add_run(text)
    p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    return p


def bullet(text, bold_lead=None):
    p = para(text, bold_lead, style="List Bullet")
    p.paragraph_format.space_after = Pt(1)
    return p


def shade(cell, hex_color):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:fill"), hex_color)
    tc_pr.append(shd)


# ------------------------------------------------------------------ title
t = doc.add_paragraph()
t.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = t.add_run("Phishing Website Detection with Deep Learning")
r.bold, r.font.size, r.font.color.rgb = True, Pt(16), RGBColor(0x1F, 0x3A, 0x5F)
t.paragraph_format.space_after = Pt(0)
s = doc.add_paragraph()
s.alignment = WD_ALIGN_PARAGRAPH.CENTER
s.add_run("Technical report — Project 2, Deep Learning Projects for Cybersecurity  ·  December 2026").italic = True
s.paragraph_format.space_after = Pt(0)
a = doc.add_paragraph()
a.alignment = WD_ALIGN_PARAGRAPH.CENTER
a.add_run("Mahdi Ben Amara & Iyed Ben Aissa").bold = True
a.paragraph_format.space_after = Pt(4)

# ------------------------------------------------------------------ 1
doc.add_heading("1. Objective and data", level=1)
para("The goal is to classify a website as phishing or legitimate from 30 properties of its URL, domain and page "
     "(SSL state, URL length, domain age, links, traffic…) and to identify which properties matter most. We use the "
     "UCI Phishing Websites dataset: 11,055 websites from PhishTank, MillerSmiles and Google search, 30 features "
     "pre-encoded as −1 (suspicious), 0 (doubtful) or 1 (legitimate-like). The model is a fully connected neural "
     "network (MLP) in PyTorch, compared with a logistic regression and a random forest. The notebook runs end to end "
     "on Google Colab in about one minute on CPU.")

# ------------------------------------------------------------------ 2
doc.add_heading("2. Challenges with the data", level=1)
bullet(" 5,206 rows (47.1 %) are exact copies of another row. Because each feature has only 2–3 values, many "
       "different websites collapse onto the same vector. With a naive random 70/15/15 split, 62 % of the test rows "
       "also appear in the training set, so the test score measures memorisation rather than generalisation. We "
       "removed exact duplicates, leaving 5,849 rows.", "Massive duplication and data leakage.")
bullet(" 64 feature vectors appear with both labels: the 30 features cannot separate these websites, which caps the "
       "achievable accuracy. We kept them (they are genuine ambiguity) but split the data with GroupShuffleSplit, "
       "one group per distinct feature vector, so that identical vectors never end up in two different splits.",
       "Conflicting labels.")
bullet(" Deduplication removed many more legitimate than phishing rows: the balance flips from 56 % legitimate to "
       "52 % phishing. All splits are checked to keep the same ratio, and we report precision, recall, F1 and "
       "ROC-AUC rather than accuracy alone.", "Shifted class balance.")
bullet(" The values are categories, not measurements. The 22 binary features are kept as one column; the 8 ternary "
       "ones are one-hot encoded so the network does not assume that “doubtful” lies halfway between the two other "
       "values (46 input columns).", "Categorical encoding.")
bullet(" Features are coarse and some depend on external services (PageRank, Alexa traffic, Google index) that have "
       "changed or disappeared since the data was collected (2015), which limits how well the model transfers to "
       "today’s phishing pages.", "Dated, pre-computed features.")

# ------------------------------------------------------------------ 3
doc.add_heading("3. Challenges with training the model", level=1)
bullet(" After deduplication only 4,089 rows remain for training, for a network of 14,721 parameters. The "
       "validation loss reaches its minimum around epoch 15 and then rises while the training loss keeps falling "
       "(Figure 1, left). We combined dropout (0.3), weight decay (AdamW, 1e-4), batch normalisation and early "
       "stopping on the validation loss (patience 15, best weights restored).", "Overfitting on a small dataset.")
bullet(" Six configurations (width, depth, dropout, learning rate) were compared on the validation set only; the "
       "test set was used once. Two hidden layers of 128 and 64 units gave the lowest validation loss (0.114); "
       "wider or deeper networks did not help, which is consistent with the low-information input.",
       "Model selection without touching the test set.")
bullet(" Training crashed whenever the last mini-batch held a single row, because batch normalisation cannot "
       "compute statistics on one example; dropping the incomplete last batch fixed it.", "A BatchNorm edge case.")
bullet(" With 880 test rows, one split can be lucky. The whole pipeline (split, training of the three models) was "
       "repeated with 5 seeds and we report mean ± standard deviation. All randomness is seeded for reproducibility.",
       "Variance of a single split.")

# ------------------------------------------------------------------ figures
tbl = doc.add_table(rows=2, cols=2)
tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
tbl.cell(0, 0).paragraphs[0].add_run().add_picture(FIG + "loss_curve.png", width=Cm(6.3))
tbl.cell(0, 1).paragraphs[0].add_run().add_picture(FIG + "fig5_cell37.png", width=Cm(7.3))
for c in (0, 1):
    tbl.cell(0, c).paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
cap = tbl.cell(1, 0).merge(tbl.cell(1, 1)).paragraphs[0]
cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = cap.add_run("Figure 1 — Left: training and validation loss of the MLP (dashed line = best epoch kept by early "
                  "stopping). Right: permutation importance, i.e. the drop in test ROC-AUC when a property is shuffled.")
run.italic, run.font.size = True, Pt(8.5)

# ------------------------------------------------------------------ 4
doc.add_heading("4. Results", level=1)
para("Table 1 compares the three models on the leak-free test set (880 websites) and over 5 random splits. The last "
     "row shows what a naive random split of the raw data would have reported.")

rows = [
    ("Model", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "Accuracy, 5 seeds"),
    ("Logistic regression", "93.75 %", "93.89 %", "94.09 %", "0.940", "0.986", "93.68 ± 0.41 %"),
    ("Random forest", "95.00 %", "95.58 %", "94.75 %", "0.952", "0.992", "95.48 ± 0.96 %"),
    ("MLP (deep learning)", "94.89 %", "94.98 %", "95.19 %", "0.951", "0.992", "95.18 ± 0.76 %"),
    ("MLP, naive leaky split", "97.17 %", "97.38 %", "96.19 %", "0.968", "0.997", "—"),
]
table = doc.add_table(rows=len(rows), cols=len(rows[0]))
table.style = "Table Grid"
table.alignment = WD_TABLE_ALIGNMENT.CENTER
for i, row in enumerate(rows):
    for j, val in enumerate(row):
        cell = table.cell(i, j)
        cell.text = ""
        p = cell.paragraphs[0]
        p.paragraph_format.space_after = Pt(0)
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(val)
        r.font.size = Pt(8.5)
        r.bold = i == 0 or (i == 3)
        if i == 0:
            shade(cell, "DCE6F1")
        if i == 4:
            r.italic = True
            r.font.color.rgb = RGBColor(0x80, 0x80, 0x80)
widths = [Cm(3.9), Cm(1.8), Cm(1.8), Cm(1.6), Cm(1.3), Cm(1.6), Cm(3.0)]
table.autofit = False
for w, col in zip(widths, table.columns):
    col.width = w
for row in table.rows:
    for w, cell in zip(widths, row.cells):
        cell.width = w
cap = doc.add_paragraph()
cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = cap.add_run("Table 1 — Test-set scores (phishing = positive class).")
r.italic, r.font.size = True, Pt(8.5)

fig2 = doc.add_paragraph()
fig2.alignment = WD_ALIGN_PARAGRAPH.CENTER
fig2.paragraph_format.space_before = Pt(4)
fig2.add_run().add_picture(FIG + "fig4_cell30.png", width=Cm(13.5))
cap = doc.add_paragraph()
cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = cap.add_run("Figure 2 — Left: MLP confusion matrix on the test set. Right: ROC curves of the three models.")
r.italic, r.font.size = True, Pt(8.5)

bullet(" The MLP reaches 94.9 % accuracy, 0.951 F1 and 0.992 ROC-AUC. Of 457 phishing sites it misses 22, and it "
       "flags 23 of 423 legitimate sites.", "Performance.")
bullet(" The MLP beats the linear baseline by about 1.5 points on every metric, so interactions between properties "
       "carry real information. It is on par with the random forest: the gap (0.3 points) is well inside one "
       "standard deviation across seeds, which is typical for small tabular datasets.", "Comparison.")
bullet(" The naive split would have reported 97.2 % accuracy, an overestimate of more than 2 points caused only by "
       "duplicated rows.", "Effect of leakage.")
bullet(" Two properties dominate: URL_of_Anchor (share of links pointing to other domains or nowhere) and "
       "SSLfinal_State (HTTPS with a trusted, old-enough certificate). Shuffling either one costs 6–7 points of "
       "ROC-AUC; every other property costs less than 1 point. Next come Prefix_Suffix (a dash in the domain, as in "
       "paypal-secure.com), web_traffic and SFH (where forms submit to). The random forest ranks the same two "
       "properties first. Page-behaviour tricks such as disabling right-click or pop-ups contribute almost nothing.",
       "Most important properties.")

# ------------------------------------------------------------------ 5
doc.add_heading("5. Conclusion", level=1)
para("The main difficulty of this project lay in the data rather than the network: almost half of the dataset is "
     "duplicated, and an honest evaluation required deduplication and a group-based split. With that in place, a "
     "small regularised MLP detects phishing sites with about 95 % accuracy and 0.99 ROC-AUC, clearly better than a "
     "linear model and as good as a random forest. Link structure and the SSL certificate are by far the strongest "
     "signals. A next step would be to compute the features on recent URLs to check how the model ages.")

doc.save("report/Technical_Report_Phishing_Detection.docx")
print("saved")
