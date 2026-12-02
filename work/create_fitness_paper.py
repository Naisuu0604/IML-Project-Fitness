"""Create the fitness-focused research paper from the saved held-out evaluation."""
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
WORK = ROOT / "work"
METRICS = json.loads((ROOT / "models" / "fitness_metrics.json").read_text(encoding="utf-8"))
DOCX = OUT / "Fitness_Activity_Classification_Research_Paper.docx"

EXERCISE_LABELS = {
    "bicycle_crunch": "Bicycle crunch",
    "crunch": "Crunch",
    "jumping_jack": "Jumping jack",
    "lunge": "Lunge",
    "mountain_climber": "Mountain climber",
    "squat": "Squat",
}
class_order = METRICS["activities"]
knn_report = json.loads(json.dumps(METRICS["models"]["knn"]))
tree_report = json.loads(json.dumps(METRICS["models"]["tree"]))

# System diagram: the two interfaces share one fitness workflow and distinct inputs.
W, H = 1800, 760
img = Image.new("RGB", (W, H), "white")
d = ImageDraw.Draw(img)
try:
    regular = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 25)
    bold = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 30)
except OSError:
    regular = bold = ImageFont.load_default()
navy, blue, green, gray, ink = "#183153", "#DCEBFA", "#DDF2EA", "#F0F2F5", "#243344"

def box(x, y, w, h, title, detail, color):
    d.rounded_rectangle((x,y,x+w,y+h), radius=23, fill=color, outline=navy, width=3)
    d.text((x+18,y+18),title,font=bold,fill=navy)
    yy=y+67
    for line in detail.split("\n"):
        d.text((x+18,yy),line,font=regular,fill=ink); yy+=35

def arrow(x1,y,x2):
    d.line((x1,y,x2,y),fill="#58738f",width=6)
    d.polygon([(x2,y),(x2-18,y-11),(x2-18,y+11)],fill="#58738f")

d.text((40,20),"Fitness activity recognition and personal coaching in one project",font=bold,fill=navy)
for x,title,detail,color in [
    (40,"Segmented exercise rep","Accelerometer + gyroscope\nSix labeled bodyweight moves",blue),
    (485,"36 statistical features","Six sensor channels\nSix summaries per channel",gray),
    (930,"KNN and Decision Tree","Fit on 17 participants\nCompare on six unseen people",blue),
    (1375,"Activity prediction","Six exercise classes\nAccuracy and macro F1",green)]:
    box(x,110,365,200,title,detail,color)
for x in (405,850,1295): arrow(x,210,x+80)
for x,title,detail,color in [
    (40,"Laptop camera","WebRTC video frames\nLocal pose tracking",gray),
    (485,"Pose and rep counter","Squat / jumping jack\nSet, phase, rep count",blue),
    (930,"Guided workout","Express, Balanced\nChallenge circuit",blue),
    (1375,"Coach feedback","Live cues and progress\nOptional clip-trained label",green)]:
    box(x,445,365,200,title,detail,color)
for x in (405,850,1295): arrow(x,545,x+80)
d.text((44,690),"The benchmark uses wearable sensor repetitions; the webcam path keeps coaching and rep tracking available in the browser.",font=regular,fill="#5B6572")
figure = WORK / "fitness_coaching_pipeline.png"
img.save(figure,dpi=(180,180))

doc=Document(); sec=doc.sections[0]
sec.top_margin=Inches(.7); sec.bottom_margin=Inches(.7); sec.left_margin=Inches(.8); sec.right_margin=Inches(.8)
sec.header_distance=Inches(.3); sec.footer_distance=Inches(.32)
normal=doc.styles["Normal"]; normal.font.name="Cambria"; normal.font.size=Pt(10.2); normal.font.color.rgb=RGBColor(27,34,43)
normal.paragraph_format.space_after=Pt(5); normal.paragraph_format.line_spacing=1.08
for name,size in (("Title",23),("Heading 1",15),("Heading 2",11.5),("Heading 3",10.5)):
    style=doc.styles[name]; style.font.name="Cambria"; style.font.size=Pt(size); style.font.bold=True; style.font.color.rgb=RGBColor(0,0,0)
    style.paragraph_format.space_before=Pt(12 if name!="Title" else 0); style.paragraph_format.space_after=Pt(5); style.paragraph_format.keep_with_next=True
    if name=="Title" and style._element.pPr is not None:
        border=style._element.pPr.find(qn("w:pBdr"))
        if border is not None: style._element.pPr.remove(border)
header=sec.header.paragraphs[0]; header.alignment=WD_ALIGN_PARAGRAPH.RIGHT
r=header.add_run("FITNESS ACTIVITY CLASSIFICATION  |  KNN AND DECISION TREE"); r.font.size=Pt(8); r.font.color.rgb=RGBColor(95,105,116)
footer=sec.footer.paragraphs[0]; footer.alignment=WD_ALIGN_PARAGRAPH.CENTER
r=footer.add_run("Research paper  •  "); r.font.size=Pt(8); r.font.color.rgb=RGBColor(100,108,116)
fld=OxmlElement("w:fldSimple"); fld.set(qn("w:instr"),"PAGE"); footer._p.append(fld)

def shade(cell,fill):
    shd=OxmlElement("w:shd"); shd.set(qn("w:fill"),fill); cell._tc.get_or_add_tcPr().append(shd)
def margins(cell,top=90,start=100,bottom=90,end=100):
    tcpr=cell._tc.get_or_add_tcPr(); mar=OxmlElement("w:tcMar")
    for tag,val in (("top",top),("start",start),("bottom",bottom),("end",end)):
        el=OxmlElement("w:"+tag); el.set(qn("w:w"),str(val)); el.set(qn("w:type"),"dxa"); mar.append(el)
    tcpr.append(mar)
def table(headers,rows,widths=None,size=8.4):
    t=doc.add_table(rows=1,cols=len(headers)); t.alignment=WD_TABLE_ALIGNMENT.CENTER; t.autofit=False
    borders=OxmlElement("w:tblBorders")
    for edge in ("top","left","bottom","right","insideH","insideV"):
        el=OxmlElement("w:"+edge); el.set(qn("w:val"),"single"); el.set(qn("w:sz"),"5"); el.set(qn("w:color"),"CBD4DF"); borders.append(el)
    t._tbl.tblPr.append(borders)
    for j,value in enumerate(headers): t.rows[0].cells[j].text=str(value)
    for row in rows:
        cells=t.add_row().cells
        for j,value in enumerate(row): cells[j].text=str(value)
    for ri,row in enumerate(t.rows):
        trpr=row._tr.get_or_add_trPr(); trpr.append(OxmlElement("w:cantSplit"))
        if ri==0:
            repeat=OxmlElement("w:tblHeader"); repeat.set(qn("w:val"),"true"); trpr.append(repeat)
        for ci,cell in enumerate(row.cells):
            cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER; margins(cell)
            if widths: cell.width=Inches(widths[ci])
            if ri==0: shade(cell,"183153")
            elif ri%2==0: shade(cell,"F0F4F9")
            for p in cell.paragraphs:
                p.paragraph_format.space_after=Pt(1); p.paragraph_format.space_before=Pt(1); p.paragraph_format.line_spacing=1
                if ci>0: p.alignment=WD_ALIGN_PARAGRAPH.CENTER
                for run in p.runs:
                    run.font.name="Cambria"; run.font.size=Pt(size)
                    if ri==0: run.font.bold=True; run.font.color.rgb=RGBColor(255,255,255)
    doc.add_paragraph().paragraph_format.space_after=Pt(1)
    return t
def para(text,style=None,keep=False):
    p=doc.add_paragraph(style=style); p.add_run(text)
    if keep: p.paragraph_format.keep_with_next=True
    return p
def bullet(text):
    p=doc.add_paragraph(style="List Bullet"); p.paragraph_format.left_indent=Inches(.26); p.paragraph_format.first_line_indent=Inches(-.16); p.paragraph_format.space_after=Pt(3); p.add_run(text); return p
def caption(text):
    p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_after=Pt(5)
    r=p.add_run(text); r.italic=True; r.font.size=Pt(8)

# Cover and abstract
p=doc.add_paragraph(style="Title"); p.alignment=WD_ALIGN_PARAGRAPH.CENTER
p.add_run("Participant Held Out Fitness Exercise Classification with KNN and Decision Trees")
p.paragraph_format.space_after=Pt(8)
p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_after=Pt(3)
r=p.add_run("A Wearable Sensor Benchmark with a Camera Guided Workout Coach"); r.bold=True; r.font.size=Pt(11); r.font.color.rgb=RGBColor(55,75,98)
p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_after=Pt(8)
r=p.add_run("Author: [Student Name]    |    Institution: [Institution]"); r.font.size=Pt(9); r.font.color.rgb=RGBColor(90,98,107)
doc.add_heading("Abstract",level=1)
abstract=("Fitness applications can identify an exercise and help a user complete a workout, but classification results can be overstated when repetitions from the same person appear in both training and test sets. This study evaluates K-nearest neighbors (KNN) and a Decision Tree for classifying six bodyweight exercises from wearable inertial sensor repetitions, while retaining a browser based camera coach for live repetition counting and guided sessions. We processed the public bodyweight exercise dataset into 36 statistical features per repetition from three accelerometer and three gyroscope axes. The project extraction produced 7,428 complete repetitions from 23 participants. A participant grouped split used 17 people for training and six unseen people for testing. KNN achieved 95.59% accuracy and 95.68% macro F1; a depth eight Decision Tree achieved 93.86% accuracy and 93.91% macro F1 on 1,904 held out repetitions. The camera coach is a separate interaction path that estimates pose, counts squats and jumping jacks, and leads timed circuits; its exercise classification performance was not measured here. The results provide a fitness specific classical machine learning baseline and a transparent distinction between measured sensor classification and live camera coaching.")
para(abstract)
p=doc.add_paragraph(); p.paragraph_format.space_after=Pt(4)
r=p.add_run("Keywords  "); r.bold=True; p.add_run("fitness activity classification, KNN, Decision Tree, wearable sensors, exercise recognition, pose estimation, personal coaching")

# 1 Introduction and statement
doc.add_heading("1 Introduction",level=1)
para("Digital fitness systems increasingly pair motion recognition with feedback such as repetition counts, rest periods, and workout cues. A classifier can help identify which exercise is being performed; a coach can help organize and pace a session. These tasks are related in the user experience but require different evidence. Wearable inertial signals can support exercise classification, while a laptop camera can estimate body pose and drive visual feedback.")
para("Many introductory activity recognition projects use datasets of walking, sitting, and other daily activities. Those labels do not directly test a fitness activity classification problem. This study therefore uses segmented bodyweight exercise repetitions and compares two classical classifiers named in the project requirement: KNN and Decision Tree. It also keeps the webcam based personal training experience in the application, with its evaluation scope stated separately.")
doc.add_heading("1.1 Problem statement",level=2)
para("Given one segmented wearable sensor repetition represented by accelerometer and gyroscope measurements, classify it as one of six bodyweight exercises using KNN or a Decision Tree. Evaluate generalization to participants absent from training. In the same fitness application, retain a webcam coach that counts selected repetitions, guides a timed circuit, and presents live progress and cues.")
doc.add_heading("1.2 Research questions",level=2)
bullet("RQ1: How accurately can KNN and a depth limited Decision Tree classify six labeled bodyweight exercises when complete participants are held out for testing?")
bullet("RQ2: How do the two models compare on accuracy, macro precision, macro recall, and macro F1 under the same participant split?")
bullet("RQ3: How can the application preserve live camera coaching alongside a fitness classifier, while avoiding unsupported claims about camera model performance?")
doc.add_heading("1.3 Contributions",level=2)
bullet("A fitness specific KNN and Decision Tree baseline on six bodyweight exercises rather than ordinary daily activities.")
bullet("A participant grouped evaluation that prevents repetitions from the same participant crossing between training and test partitions.")
bullet("A camera guided workout flow that retains live pose visualization, rule based squat and jumping jack counts, circuit timing, and coaching cues.")
bullet("A clear separation between wearable sensor benchmark results and webcam coaching, whose learned activity classification still requires separately labeled camera clips.")

# 2 Related work
doc.add_heading("2 Related Work",level=1)
doc.add_heading("2.1 Wearable exercise recognition",level=2)
para("Public wearable motion datasets make it possible to study structured exercise repetitions rather than only broad daily activity categories. Ebert and colleagues released bodyweight exercise sensor recordings with repetitions from multiple participants, including jumping jacks, squats, lunges, crunches, bicycle crunches, and mountain climbers [1]. The accompanying work on recurrent human motion studies both exercise recognition and qualitative movement assessment from sensor time series [2].")
doc.add_heading("2.2 Classical supervised models",level=2)
para("KNN predicts a label from nearby examples in a scaled feature space [3]. A Decision Tree divides feature space into threshold based rules and can provide a compact representation of its decisions [4]. Both are suitable for an interpretable course project, but their performance depends on feature construction, participant variation, class balance, and evaluation design. Results from a random repetition split can be optimistic if the same participant contributes examples to both partitions.")
doc.add_heading("2.3 Camera based coaching",level=2)
para("Single camera pose estimators provide body landmarks that can support interactive movement interfaces. BlazePose reports 33 body landmarks for efficient pose tracking [5]. In this project, pose landmarks support repetition phase rules and coaching overlays. They are not the input features used in the quantitative wearable benchmark. A separate browser clip classifier can be trained on labeled camera examples, but its accuracy must be measured with its own participant held out video data.")
doc.add_heading("2.4 Study gap",level=2)
para("Prior exercise recognition work shows that multi dimensional sensor signals can support high recognition performance when paired with event segmentation and tuned analysis methods [2]. This project asks a narrower, reproducible question: how do two fixed classical classifiers perform on compact per repetition inertial summaries under a participant grouped split? It then demonstrates how an exercise classification study can coexist with a live camera workout coach without using benchmark scores as proof of camera performance.")

# 3 Method
doc.add_heading("3 Proposed Method and System Architecture",level=1)
para("The project has two input paths. The benchmark path transforms a segmented repetition into sensor summary features and predicts an exercise with KNN or a Decision Tree. The coaching path receives camera frames, estimates pose, counts selected movements with explicit geometric phase rules, and guides the workout timer. Figure 1 shows how they fit in one product while keeping their inputs distinct.")
p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_after=Pt(1); p.add_run().add_picture(str(figure),width=Inches(6.65))
caption("Figure 1. Wearable exercise classification and webcam coaching paths in the fitness application.")
doc.add_heading("3.1 Classification formulation",level=2)
para("For repetition i, let xᵢ ∈ R³⁶ be the feature vector and yᵢ ∈ {bicycle crunch, crunch, jumping jack, lunge, mountain climber, squat} the exercise label. The classification objective is to learn f(xᵢ) that predicts the exercise for a participant not observed during training.")
para("Each repetition includes six sensor signals: acceleration X, Y, and Z, and rotation X, Y, and Z from the dataset’s BL sensor location. For every signal s, we compute six summary statistics: mean, standard deviation, minimum, maximum, root mean square, and mean absolute first difference. Thus, xᵢ = [φ(s₁), …, φ(s₆)] and the feature count is 6 × 6 = 36.")
para("KNN standardizes each feature using training partition means and standard deviations, then assigns the majority label among the five nearest training repetitions under Euclidean distance. The Decision Tree uses Gini impurity G = 1 − Σc p(c)², maximum depth 8, minimum leaf size 3, and random seed 42. Standardization is applied to KNN and not to the tree.")
doc.add_heading("3.2 Dataset processing",level=2)
para("We downloaded the participant archives from the public bodyweight exercise repository [1]. For each archived exercise set, the INFO metadata gives the number of repetitions. A repetition was retained when all six BL accelerometer and gyroscope signals were present and contained at least four finite values. The exercise folder supplies the activity label. This extraction yielded 7,428 complete feature rows from 23 participant archives across six classes.")
para("The repository description reports 7,352 segmented repetitions, while the archived files yielded 7,428 complete BL feature rows with this extraction. We report the count produced by the stated script and record the discrepancy as a data accounting limitation for follow up. Push ups and Russian twists are excluded because the repository marks them as not segmented and labeled.")
doc.add_heading("3.3 Camera coach",level=2)
para("The local Streamlit application receives browser WebRTC frames and estimates body pose with MediaPipe. The live counter uses visible knee angles to detect squat down and standing phases, and wrist and ankle positions to detect the open and closed states of jumping jacks. Guided workouts sequence warmup, repetitions, recovery, and cooldown steps; progress and cues update during the session. These thresholds drive the coach and are not learned by the benchmark models. Camera activity classification remains an optional, separately trained model based on user supplied labeled clips.")

# 4 Experiments
doc.add_heading("4 Experimental Setup",level=1)
doc.add_heading("4.1 Dataset and participant split",level=2)
para("The processed table contains 7,428 repetitions from 23 participants. We used GroupShuffleSplit with test_size = 0.25 and random_state = 0, selecting the first split with all six labels represented in both partitions. This placed 17 participants (5,524 repetitions) in training and six participants (1,904 repetitions) in testing. No participant appears in both partitions. The resulting test split is fixed and should not be interpreted as repeated cross validation.")
caption("Table 1. Processed fitness repetition data and grouped evaluation split.")
table(["Partition","Participants","Repetitions","Activities"],[
    ("Training","17","5,524","All six classes"),("Held out test","6","1,904","All six classes"),("Total","23","7,428","Six bodyweight exercises")],[1.3,1.3,1.3,3.0],8.5)
doc.add_heading("4.2 Baselines and implementation",level=2)
para("The KNN baseline uses k = 5, uniform voting, and a StandardScaler fitted only on training data. The tree uses Gini criterion, max_depth = 8, min_samples_leaf = 3, and random_state = 42. No hyperparameter search was conducted. Python, pandas, NumPy, and scikit learn were used in the local project. The model script saves both fitted estimators and a JSON report containing the split, metrics, classification report, and confusion matrix.")
doc.add_heading("4.3 Metrics",level=2)
para("Accuracy is the share of held out repetitions classified correctly. Macro precision, recall, and F1 are the unweighted averages of the corresponding six class scores. Macro metrics give each exercise equal weight. The confusion matrix reports actual classes as rows and predicted classes as columns. We report no camera classification score, repetition count error, latency, or coaching quality score because those outcomes were not measured against annotated camera sessions.")

# 5 Results
doc.add_heading("5 Results",level=1)
para("KNN achieved the strongest overall result, with 95.59% accuracy and 95.68% macro F1. The Decision Tree reached 93.86% accuracy and 93.91% macro F1. Both models were evaluated on the same 1,904 repetitions from six participants excluded from training. This supports a fitness activity classification result for the wearable sensor input and this fixed split.")
def pct(v): return f"{v*100:.2f}%"
metric_rows=[]
for key,label in (("knn","KNN"),("tree","Decision Tree")):
    q=METRICS["models"][key]
    metric_rows.append((label,pct(q["accuracy"]),pct(q["macro_precision"]),pct(q["macro_recall"]),pct(q["macro_f1"])))
caption("Table 2. Held out participant performance by classifier.")
t=table(["Classifier","Accuracy","Macro precision","Macro recall","Macro F1"],metric_rows,[1.4,1.0,1.25,1.15,1.0],8.3)
for row in t.rows[1:]:
    if row.cells[0].text=="KNN":
        for cell in row.cells[1:]:
            for run in cell.paragraphs[0].runs: run.bold=True
doc.add_heading("5.1 Per exercise performance",level=2)
doc.paragraphs[-1].paragraph_format.page_break_before=True
knn_lines=METRICS["models"]["knn"]["classification_report"].splitlines()
tree_lines=METRICS["models"]["tree"]["classification_report"].splitlines()
def report_scores(lines):
    out={}
    for line in lines:
        parts=line.split()
        if len(parts)==5 and parts[0] in class_order:
            out[parts[0]]=float(parts[3])
    return out
knn_f1=report_scores(knn_lines); tree_f1=report_scores(tree_lines)
caption("Table 3. Per exercise F1 scores on the held out participants.")
table(["Exercise","KNN F1","Decision Tree F1"],[(EXERCISE_LABELS[c],pct(knn_f1[c]),pct(tree_f1[c])) for c in class_order],[2.7,1.75,1.9],8.5)
para("For KNN, jumping jack and lunge were the most accurately separated classes by F1, while crunch and squat were the most challenging. The tree showed a similar pattern, with squat recall lower than its precision. This suggests that errors concentrate in movements whose sensor summaries overlap, rather than appearing equally across all exercises.")
doc.add_heading("5.2 Error patterns",level=2)
para("The KNN confusion matrix shows that 59 squat repetitions were predicted as crunch and 10 bicycle crunches were also predicted as crunch. Most jumping jack and lunge test repetitions were correctly identified. A single accuracy value therefore hides useful information about which exercise pairs the coach or interface might need to distinguish more carefully.")
caption("Table 4. KNN confusion matrix; actual exercise by row and predicted exercise by column.")
knn_matrix=METRICS["models"]["knn"]["confusion_matrix"]
short={"bicycle_crunch":"Bicycle crunch","crunch":"Crunch","jumping_jack":"Jumping jack","lunge":"Lunge","mountain_climber":"Mountain climber","squat":"Squat"}
table(["Actual ↓ / Predicted →"]+[short[c] for c in class_order],[[short[c]]+row for c,row in zip(class_order,knn_matrix)],[1.65,.9,.8,1.05,.8,1.15,.7],7.4)

# 6 Discussion, 7 limits and 8 conclusion
doc.add_heading("6 Discussion",level=1)
para("The results show that simple summary statistics paired with classical classifiers can separate six exercise classes on a participant grouped test split. KNN exceeded the constrained tree by 1.73 percentage points in accuracy and 1.77 points in macro F1. This modest difference is specific to the selected features, split, and fixed hyperparameters. The tree remains useful as a compact rule based model, while KNN offers the better score in this run.")
para("The project adds an interactive training experience around exercise recognition: a camera can count selected movements, show cues, and lead a timed circuit. The quantitative benchmark and the camera path use different inputs. A wearable sensor score does not establish the webcam model’s accuracy or the rep counter’s correctness. Keeping that distinction allows the product to retain coaching without presenting unmeasured claims as experimental results.")
doc.add_heading("7 Limitations and future work",level=1)
for text in [
    "The benchmark uses wearable inertial sensors rather than camera landmarks. The classifier results cannot be transferred directly to webcam input.",
    "The repository description reports 7,352 labeled repetitions; this parser found 7,428 complete feature rows. The source archive and counting criteria need reconciliation.",
    "The fixed test partition contains six unseen people. Repeated grouped cross validation and confidence intervals would better describe uncertainty.",
    "The dataset includes six labeled exercise classes. Push ups and Russian twists were not segmented and labeled in the source release.",
    "The camera coach’s geometric thresholds and guided cues were not validated against manual repetition annotations or expert form ratings.",
    "Future work should collect labeled webcam clips from multiple participants and evaluate exercise classification, rep count error, latency, and feedback quality with participant separated splits."
]: bullet(text)
doc.add_heading("8 Conclusion",level=1)
para("This project addresses Fitness Activity Classification using KNN and Decision Tree with a six class bodyweight exercise benchmark. Under a split that holds six participants out of training, KNN reached 95.59% accuracy and the Decision Tree reached 93.86%. The application also preserves its personal coaching experience through live camera pose tracking, repetition counting, guided circuits, and feedback cues. The current empirical classification scores describe wearable sensor repetitions; camera recognition and coaching accuracy remain future evaluation tasks.")
doc.add_heading("9 Reproducibility and references",level=1)
doc.add_heading("9.1 Reproduce the benchmark",level=2)
for text in ["Download or use the included participant ZIP archives in data/body_weight_exercises/.","Run prepare_fitness_dataset.py to create data/fitness_repetitions.csv with 36 summary features per repetition.","Run activity_classifier.py to create fitness_knn.joblib, fitness_tree.joblib, and fitness_metrics.json in models/.","Run streamlit run streamlit_app.py to explore the benchmark and use the webcam coach."]:
    bullet(text)
doc.add_heading("References",level=2)
refs=[
"[1] A. Ebert, C. Marouane, C. Ungnadner, and A. Klein, “An Open, Labeled Dataset for Analysis and Assessment of Human Motion,” in Wireless Mobile Communication and Healthcare, MobiHealth 2017, pp. 99–106, 2018. https://doi.org/10.1007/978-3-319-98551-0_12. Dataset repository: https://github.com/andrebert/body-weight-exercises.",
"[2] A. Ebert, M. T. Beck, A. Mattausch, L. Belzner, and C. Linnhoff-Popien, “Qualitative Assessment of Recurrent Human Motion,” in Proc. 25th European Signal Processing Conference (EUSIPCO), 2017, pp. 306–310. https://doi.org/10.23919/EUSIPCO.2017.8081218.",
"[3] T. M. Cover and P. E. Hart, “Nearest neighbor pattern classification,” IEEE Transactions on Information Theory, vol. 13, no. 1, pp. 21–27, 1967. https://doi.org/10.1109/TIT.1967.1053964.",
"[4] L. Breiman, J. H. Friedman, R. A. Olshen, and C. J. Stone, Classification and Regression Trees. Belmont, CA: Wadsworth, 1984.",
"[5] V. Bazarevsky et al., “BlazePose: On-device real-time body pose tracking,” arXiv:2006.10204, 2020. https://doi.org/10.48550/arXiv.2006.10204.",
"[6] F. Pedregosa et al., “Scikit-learn: Machine learning in Python,” Journal of Machine Learning Research, vol. 12, pp. 2825–2830, 2011."
]
for ref in refs:
    p=doc.add_paragraph(); p.paragraph_format.left_indent=Inches(.25); p.paragraph_format.first_line_indent=Inches(-.25); p.paragraph_format.space_after=Pt(3)
    r=p.add_run(ref); r.font.size=Pt(8.2)

doc.core_properties.title="Participant Held Out Fitness Exercise Classification with KNN and Decision Trees"
doc.core_properties.subject="Fitness exercise classification and a camera guided workout coach"
doc.core_properties.author=""
doc.core_properties.keywords="fitness classification, KNN, Decision Tree, exercise recognition, wearable sensors, personal coach"
doc.save(DOCX)
print(DOCX)
