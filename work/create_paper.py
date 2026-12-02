from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.section import WD_SECTION
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT = Path('/Users/patelanshul/Documents/Codex/2026-10-31/1-title-abstract-title-specific-and')
OUT = ROOT / 'outputs'
WORK = ROOT / 'work'
OUT.mkdir(exist_ok=True)

# A compact, print-friendly pipeline figure.
W, H = 1800, 860
img = Image.new('RGB', (W, H), 'white')
d = ImageDraw.Draw(img)
try:
    font = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf', 31)
    bold = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial Bold.ttf', 33)
    small = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf', 25)
except OSError:
    font = ImageFont.load_default(); bold = font; small = font
navy = '#183153'; blue = '#DCEBFA'; green = '#DDF2EA'; gray = '#F0F2F5'; line = '#55708F'; dark = '#1E2937'
def box(x1,y1,x2,y2,title,sub,fill):
    d.rounded_rectangle((x1,y1,x2,y2), radius=22, fill=fill, outline=navy, width=3)
    d.text((x1+18,y1+17), title, font=bold, fill=navy)
    y=y1+62
    for s in sub.split('\n'):
        d.text((x1+18,y), s, font=small, fill=dark); y+=35
def arrow(x1,y1,x2,y2):
    d.line((x1,y1,x2,y2), fill=line, width=6)
    import math
    a=math.atan2(y2-y1,x2-x1); L=20
    for da in (2.55,-2.55):
        d.line((x2,y2,x2+L*math.cos(a+da),y2+L*math.sin(a+da)), fill=line, width=6)
d.text((40,22),'Offline benchmark and live camera prototype share the app but answer different questions',font=bold,fill=navy)
# Benchmark row
box(40,105,390,310,'UCI HAR benchmark','30 participants\n6 daily activities',blue)
box(485,105,850,310,'Input representation','Six sensor means\nor all 561 features',gray)
box(945,105,1310,310,'Classifiers','KNN with scaling\nDecision Tree',blue)
box(1405,105,1760,310,'Evaluation','Official subject split\nAccuracy and macro F1',green)
for a,b in ((390,485),(850,945),(1310,1405)): arrow(a,207,b,207)
# Local camera row
box(40,500,390,715,'Laptop camera','WebRTC to local app\nRGB video frames',gray)
box(485,500,850,715,'Pose estimation','MediaPipe Pose\n33 world landmarks',blue)
box(945,500,1310,715,'Pose windows','Normalize by hip\n30 frames; 396 values',blue)
box(1405,500,1760,715,'Live feedback','Angle-based rep counter\nOptional clip-trained labels',green)
for a,b in ((390,485),(850,945),(1310,1405)): arrow(a,602,b,602)
d.text((44,766),'The sensor benchmark is evaluated quantitatively. The camera path is a prototype; its 38 labeled windows contain squats only.',font=small,fill='#5B6572')
fig_path = WORK / 'research_pipeline.png'
img.save(fig_path, dpi=(180,180))

doc = Document()
sec = doc.sections[0]
sec.top_margin = Inches(.72); sec.bottom_margin = Inches(.72); sec.left_margin = Inches(.82); sec.right_margin = Inches(.82)
sec.header_distance = Inches(.32); sec.footer_distance = Inches(.35)
styles = doc.styles
normal = styles['Normal']; normal.font.name='Cambria'; normal.font.size=Pt(10.5); normal.font.color.rgb=RGBColor(25,31,39)
normal.paragraph_format.space_after=Pt(5); normal.paragraph_format.line_spacing=1.08
for sty_name, size in [('Title',23),('Heading 1',15),('Heading 2',11.5),('Heading 3',10.5)]:
    st=styles[sty_name]; st.font.name='Cambria'; st.font.size=Pt(size); st.font.bold=True; st.font.color.rgb=RGBColor(0,0,0)
    st.paragraph_format.space_before=Pt(12 if sty_name!='Title' else 0); st.paragraph_format.space_after=Pt(5); st.paragraph_format.keep_with_next=True
    if sty_name == 'Title' and st._element.pPr is not None:
        title_border = st._element.pPr.find(qn('w:pBdr'))
        if title_border is not None: st._element.pPr.remove(title_border)
styles['Heading 1'].paragraph_format.page_break_before=False

# Header and page-number footer
header = sec.header.paragraphs[0]
header.alignment = WD_ALIGN_PARAGRAPH.RIGHT
r=header.add_run('HUMAN ACTIVITY RECOGNITION  |  COMPARATIVE STUDY'); r.font.name='Cambria'; r.font.size=Pt(8); r.font.color.rgb=RGBColor(90,100,112)
footer=sec.footer.paragraphs[0]; footer.alignment=WD_ALIGN_PARAGRAPH.CENTER
run=footer.add_run('Course research paper draft  •  '); run.font.size=Pt(8); run.font.color.rgb=RGBColor(100,108,116)
fld=OxmlElement('w:fldSimple'); fld.set(qn('w:instr'),'PAGE'); footer._p.append(fld)

def shade(cell, fill):
    tcPr=cell._tc.get_or_add_tcPr(); shd=OxmlElement('w:shd'); shd.set(qn('w:fill'),fill); tcPr.append(shd)
def cell_margins(cell, top=90, start=105, bottom=90, end=105):
    tc=cell._tc; tcPr=tc.get_or_add_tcPr(); mar=tcPr.first_child_found_in('w:tcMar')
    if mar is None: mar=OxmlElement('w:tcMar'); tcPr.append(mar)
    for m,v in [('top',top),('start',start),('bottom',bottom),('end',end)]:
        node=mar.find(qn('w:'+m))
        if node is None: node=OxmlElement('w:'+m); mar.append(node)
        node.set(qn('w:w'),str(v)); node.set(qn('w:type'),'dxa')
def set_borders(table, color='C7D0DA'):
    tblPr=table._tbl.tblPr; borders=OxmlElement('w:tblBorders')
    for edge in ('top','left','bottom','right','insideH','insideV'):
        el=OxmlElement('w:'+edge); el.set(qn('w:val'),'single'); el.set(qn('w:sz'),'5'); el.set(qn('w:color'),color); borders.append(el)
    tblPr.append(borders)
def format_table(table, header=True, widths=None, font_size=8.5):
    table.alignment=WD_TABLE_ALIGNMENT.CENTER; table.autofit=False
    set_borders(table)
    if widths:
        for row in table.rows:
            for i,w in enumerate(widths): row.cells[i].width=Inches(w)
    for ri,row in enumerate(table.rows):
        tr_pr = row._tr.get_or_add_trPr()
        if header and ri == 0:
            repeat = OxmlElement('w:tblHeader'); repeat.set(qn('w:val'), 'true'); tr_pr.append(repeat)
        tr_pr.append(OxmlElement('w:cantSplit'))
        for ci,cell in enumerate(row.cells):
            cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER; cell_margins(cell)
            if header and ri==0: shade(cell, '183153')
            elif ri%2==0: shade(cell,'F1F5F9')
            for p in cell.paragraphs:
                p.paragraph_format.space_after=Pt(1); p.paragraph_format.space_before=Pt(1); p.paragraph_format.line_spacing=1.0
                p.alignment=WD_ALIGN_PARAGRAPH.CENTER if ci>0 else WD_ALIGN_PARAGRAPH.LEFT
                for rr in p.runs:
                    rr.font.name='Cambria'; rr.font.size=Pt(font_size)
                    if header and ri==0: rr.font.bold=True; rr.font.color.rgb=RGBColor(255,255,255)
def add_table(headers, rows, widths, size=8.5):
    t=doc.add_table(rows=1, cols=len(headers))
    for c,h in zip(t.rows[0].cells,headers): c.text=str(h)
    for row in rows:
        cells=t.add_row().cells
        for c,v in zip(cells,row): c.text=str(v)
    format_table(t,True,widths,size)
    doc.add_paragraph().paragraph_format.space_after=Pt(2)
    return t
def para(text='', style=None, align=None, bold_prefix=None):
    p=doc.add_paragraph(style=style)
    if align is not None: p.alignment=align
    if bold_prefix and text.startswith(bold_prefix):
        p.add_run(bold_prefix).bold=True; p.add_run(text[len(bold_prefix):])
    else: p.add_run(text)
    return p
def bullet(text):
    p=doc.add_paragraph(style='List Bullet'); p.paragraph_format.left_indent=Inches(.28); p.paragraph_format.first_line_indent=Inches(-.17); p.paragraph_format.space_after=Pt(4); p.add_run(text); return p

# Title and abstract
p=doc.add_paragraph(style='Title'); p.alignment=WD_ALIGN_PARAGRAPH.CENTER
if p._p.pPr is not None:
    title_border = p._p.pPr.find(qn('w:pBdr'))
    if title_border is not None: p._p.pPr.remove(title_border)
p.add_run('Feature Dimensionality in Subject Disjoint Smartphone Activity Recognition')
p.paragraph_format.space_after=Pt(8)
p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_after=Pt(2)
r=p.add_run('KNN and Decision Tree Benchmarks with a Camera Guided Fitness Prototype'); r.bold=True; r.font.size=Pt(11); r.font.color.rgb=RGBColor(55,75,98)
p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_after=Pt(2)
r=p.add_run('Author: [Student Name]    |    Institution: [Institution]'); r.font.size=Pt(9); r.font.color.rgb=RGBColor(90,98,107)

doc.add_heading('Abstract', level=1)
abstract=('This study measures the tradeoff between compact sensor input and full feature input for two classical human activity recognition models, and documents how the same project extends to a laptop-camera fitness prototype. Using the official subject-disjoint split of the UCI Human Activity Recognition Using Smartphones dataset, we trained a five-nearest-neighbor classifier and a depth-eight decision tree on either six mean inertial features or all 561 released features. The split contains 7,352 training windows from 21 participants and 2,947 test windows from nine unseen participants, across six daily activities. With six features, KNN achieved 55.38% accuracy and 54.64% macro F1; the decision tree achieved 53.10% and 53.01%. With all 561 features, the scores rose to 88.36% accuracy and 88.05% macro F1 for KNN, and 86.83% and 86.46% for the tree. Thus, the six-feature input reduced dimensionality by 98.93% but lost roughly 33 percentage points of accuracy. A separate browser-based prototype uses MediaPipe pose landmarks for live rep counting and optional video classification. Its current labeled video file contains 38 squat windows and no second class, so we do not report video-model accuracy. These results give a reproducible baseline and show why a functioning camera demonstration should be evaluated separately from benchmark classification performance.')
para(abstract)
p=doc.add_paragraph(); p.paragraph_format.space_after=Pt(2)
r=p.add_run('Keywords  '); r.bold=True; p.add_run('human activity recognition, K-nearest neighbors, decision tree, feature reduction, inertial sensors, pose estimation, fitness coaching')

# 1 Introduction
doc.add_heading('1 Introduction', level=1)
para('Human activity recognition (HAR) assigns activity labels to measurements collected while a person moves. Smartphone accelerometers and gyroscopes support low-cost recognition without a dedicated motion-capture room. Camera-based pose estimation offers a different path: it can estimate body landmarks from ordinary video and provide direct exercise feedback. These modalities solve related but distinct tasks. A sensor model that distinguishes walking from sitting does not, by itself, count squats or assess exercise form.')
para('The UCI HAR benchmark made smartphone-based classification reproducible by releasing data from 30 participants performing six activities, with training and test subjects kept separate [1], [2]. The dataset is widely useful for comparing models, but a small feature subset can change performance substantially. Meanwhile, pose-estimation work has made single-camera feedback technically practical, while user-specific movement, occlusion, camera angle, and task differences remain relevant limits [5], [6].')
para('This paper studies a concrete feature-reduction question using the exact KNN and decision-tree models implemented in the project: how much test performance is lost when six mean accelerometer and gyroscope features replace the 561-feature UCI representation? We also describe the browser-based camera coach as an engineering prototype, but do not treat it as a validated exercise classifier.')
doc.add_heading('1.1 Research questions', level=2)
doc.paragraphs[-1].paragraph_format.page_break_before=True
bullet('RQ1: How do KNN and a decision tree compare on the official participant-disjoint UCI HAR test split when trained with six mean sensor features?')
bullet('RQ2: What accuracy and macro-F1 change occurs when those six features are replaced by the full 561-feature representation?')
bullet('RQ3: Which claims about the camera coaching path are supported by the current labeled video data?')
doc.add_heading('1.2 Contributions', level=2)
bullet('A reproducible comparison of KNN and a constrained decision tree using the official UCI HAR participant split.')
bullet('A paired feature ablation that measures the effect of reducing the input from 561 variables to six readily interpretable sensor means.')
bullet('A transparent description of a local camera-coaching prototype and an explicit boundary between benchmark results and unevaluated webcam classification.')
para('The study does not introduce a new classifier or claim state-of-the-art performance. Its contribution is a controlled, project-specific baseline and a careful separation of sensor benchmark findings from camera-demo capability.')

# 2 related work
doc.add_heading('2 Related Work', level=1)
doc.add_heading('2.1 Smartphone inertial activity recognition', level=2)
para('Anguita and colleagues introduced the UCI HAR collection to support reproducible smartphone activity-recognition research. Participants wore a waist-mounted phone and performed walking, stair ascent, stair descent, sitting, standing, and lying activities. The supplied feature vectors summarize time- and frequency-domain signals from fixed windows [1], [2]. This dataset supports controlled comparison, but its labels describe everyday activities rather than structured fitness exercises.')
doc.add_heading('2.2 Classical supervised classifiers', level=2)
para('K-nearest neighbors predicts a query from labels among nearby training instances [3]. Its behavior depends on distance and feature scale, so this experiment standardizes the input dimensions before KNN. A classification tree recursively partitions feature space into readable decision rules; tree depth controls the complexity of those rules [4]. These models are useful baselines because they are straightforward to train and inspect. Their simplicity does not guarantee strong performance when the input representation discards informative variation.')
doc.add_heading('2.3 Camera pose estimation for fitness interaction', level=2)
para('BlazePose was designed for efficient single-person body landmark tracking and reports 33 body keypoints for real-time applications [5]. Later work extended this direction with 3D body and hand landmarks for interactive use cases [6]. Pose landmarks can support rule-based rep counting, while learned activity classification requires labeled sequences that cover each target activity and meaningful variation in how people perform it.')
doc.add_heading('2.4 Generalization and the research gap', level=2)
para('Recent HAR benchmarks emphasize that device, placement, user, and collection-protocol differences can shift sensor distributions, motivating cross-dataset evaluation [7]. This project provides a narrower but reproducible comparison: the same two classifiers are evaluated under one participant-disjoint benchmark split and two feature dimensions. Its webcam path is not cross-validated and does not contain adequate labeled classes. The gap addressed here is therefore specific: quantify the representation tradeoff in the implemented baseline and document what evidence is still needed before making claims about live fitness classification.')

# 3 method
doc.add_heading('3 Proposed Method and System Architecture', level=1)
para('The application contains two related but experimentally separate pathways. The sensor pathway answers the paper’s quantitative questions. The camera pathway demonstrates how a local workout interface can use pose landmarks. Figure 1 shows both paths and marks the evaluation boundary.')
p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_after=Pt(1)
p.add_run().add_picture(str(fig_path), width=Inches(6.65))
p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_after=Pt(7)
r=p.add_run('Figure 1. Sensor benchmark and camera prototype pathways. Only the sensor classifier comparison is evaluated quantitatively here.'); r.italic=True; r.font.size=Pt(8.5)

doc.add_heading('3.1 Sensor classification formulation', level=2)
para('Each sensor window is represented by a feature vector x in R^d and activity label y in one of six classes. The task is to learn a mapping f(x) that predicts y for held-out participants. The six-feature representation contains the mean of body acceleration along X, Y, and Z and the mean of angular velocity along X, Y, and Z. The comparison representation uses all 561 released features. The reduction ratio is 1 - 6/561 = 0.9893, or 98.93%.')
para('For KNN, the distance from test vector x to training example x_i after standardization is d(x,xᵢ) = √Σⱼ(zⱼ - zᵢⱼ)². The predicted class is the majority label among the five nearest training samples. For a node with class proportions p_c, the tree uses Gini impurity G = 1 - Σc(p_c²); it selects feature thresholds that reduce the weighted impurity of child nodes. The implementation limits tree depth to eight and uses random_state = 42.')
doc.add_heading('3.2 Camera coaching pathway', level=2)
para('The local browser app sends video frames to a local Streamlit-WebRTC process. MediaPipe Pose estimates up to 33 body landmarks. For the optional video classifier, each valid pose is centered on the hip midpoint and divided by shoulder-to-hip torso length. A rolling 30-frame window is summarized by four statistics: coordinate-wise mean, standard deviation, range, and mean absolute frame-to-frame change. Concatenating those summaries produces 396 inputs per window. The optional KNN and tree video models can be trained only after labeled examples exist for at least two activities.')
para('Rep counting is a separate rule-based function. Squat phase changes use the average visible knee angle: below 105 degrees marks the lowered phase; above 155 degrees after lowering increments the count. Jumping-jack counting uses visible wrist and ankle positions to detect open and closed body states. These thresholds are implementation choices, not learned parameters or a clinically validated form assessment. The current data/video_samples.csv file contains 38 windows labeled squat and no other activity, so it cannot support a multi-class video-model score.')
doc.add_heading('3.3 Training algorithm', level=2)
for s in [
'Load the official UCI HAR training and test partitions and their activity labels.',
'Construct either the six-column feature matrix or the full 561-column matrix without changing the official subject assignment.',
'Fit StandardScaler on the training partition and apply it to the test partition for KNN; pass unscaled features to the decision tree.',
'Train KNN with k = 5 and uniform voting, or train a Gini decision tree with maximum depth eight and random_state = 42.',
'Predict all test labels and compute accuracy, macro precision, macro recall, macro F1, and a confusion matrix.',
'Repeat the same model settings for the second feature representation and compare paired results.'
]:
    bullet(s)

# 4 experiments
doc.add_heading('4 Experimental Setup', level=1)
doc.add_heading('4.1 Dataset and split', level=2)
para('The UCI HAR data files shipped with the project contain 7,352 labeled training windows and 2,947 test windows. The official split assigns 21 participants to training and nine different participants to testing. Each example is a precomputed 2.56-second window from 50 Hz smartphone inertial signals, with 50% overlap in the original collection protocol [1], [2]. The test set contains all six target activities. We use the supplied split and do not shuffle windows across participants.')
cap=doc.add_paragraph(); cap.paragraph_format.keep_with_next=True; cap.paragraph_format.space_after=Pt(4); cap.alignment=WD_ALIGN_PARAGRAPH.CENTER; cr=cap.add_run('Table 1. Official UCI HAR partition summary.'); cr.italic=True; cr.font.size=Pt(8.5)
add_table(['Partition','Participants','Windows','Use'],[
('Training','21','7,352','Fit models and KNN scaler'),
('Test','9','2,947','Final held-out evaluation'),
('Total','30','10,299','Six daily activity classes')],[1.25,1.05,1.05,2.95],8.5)
doc.add_heading('4.2 Baselines and implementation', level=2)
para('The primary baselines are KNN (k = 5) and a decision tree (maximum depth = 8), matching activity_classifier.py. Both are evaluated on six features and on all 561 features. KNN uses a StandardScaler fitted only on training data and Euclidean distance through scikit-learn’s default Minkowski metric with p = 2 [8]. The tree uses Gini impurity, the scikit-learn default, and random_state = 42. No hyperparameter search is performed; the results therefore describe these fixed project settings rather than optimized models.')
para('The supplied webcam-learning code uses separate feature engineering and model settings. Those optional video models are not included in the benchmark table because the available pose-window labels contain only one class. No video classification accuracy, rep-count error, frame rate, or end-to-end latency was measured in this study.')
doc.add_heading('4.3 Evaluation metrics', level=2)
para('Accuracy is the proportion of test windows classified correctly. For each class, precision = TP/(TP+FP), recall = TP/(TP+FN), and F1 = 2PR/(P+R). Macro precision, recall, and F1 are the unweighted mean of their six class-level values. Macro F1 gives each activity equal weight, so it is less dominated by the slightly larger classes than weighted F1. The confusion matrix reports actual classes by rows and predicted classes by columns.')

# 5 results
doc.add_heading('5 Results', level=1)
para('Table 2 summarizes the controlled feature comparison. The full-feature KNN model achieved the best accuracy (88.36%) and macro F1 (88.05%). Restricting KNN to six means lowered accuracy by 32.98 percentage points and macro F1 by 33.41 points. The decision tree showed a similar reduction: 33.73 percentage points in accuracy and 33.44 points in macro F1. The six-feature models performed above the test-set majority-class rate of 18.22%, but their errors remain too frequent for dependable activity feedback.')
add_table(['Classifier','Features','Accuracy','Macro precision','Macro recall','Macro F1'],[
('KNN','6','55.38%','55.22%','54.81%','54.64%'),
('Decision Tree','6','53.10%','53.30%','53.07%','53.01%'),
('KNN','561','88.36%','89.17%','87.85%','88.05%'),
('Decision Tree','561','86.83%','86.84%','86.42%','86.46%')],[1.22,.65,.9,1.12,1.0,1.0],8.2)
p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_after=Pt(8)
r=p.add_run('Table 2. Held-out performance on 2,947 windows from nine unseen participants. Best score in each metric is bold.'); r.italic=True; r.font.size=Pt(8)
# bold best table cell values
for row in doc.tables[-1].rows:
    if row.cells[0].text=='KNN' and row.cells[1].text=='561':
        for c in row.cells[2:]:
            for rr in c.paragraphs[0].runs: rr.bold=True

doc.add_heading('5.1 Per-class performance', level=2)
para('The full-feature KNN model performed best on LAYING (F1 = 97.53%) and WALKING_UPSTAIRS (89.46%), while SITTING was the weakest of the six classes (81.84%). With six features, class-level F1 ranged from 47.69% for WALKING_UPSTAIRS to 66.21% for LAYING. This indicates that the small mean-only input loses information needed to separate both dynamic stair activities and static postures.')
add_table(['Activity','KNN F1 with 6 features','KNN F1 with 561 features'],[
('WALKING','55.39%','89.20%'),('WALKING_UPSTAIRS','47.69%','89.46%'),('WALKING_DOWNSTAIRS','50.00%','83.93%'),('SITTING','53.41%','81.84%'),('STANDING','55.16%','86.36%'),('LAYING','66.21%','97.53%')],[2.2,2.0,2.25],8.5)
p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_after=Pt(8)
r=p.add_run('Table 3. Per-class F1 for KNN under the two feature representations.'); r.italic=True; r.font.size=Pt(8)

doc.add_heading('5.2 Confusion matrix for the best model', level=2)
para('The 561-feature KNN confusion matrix in Table 4 shows that most remaining errors occur between activities with related motion or posture. WALKING_DOWNSTAIRS was most often confused with WALKING (61 windows) and WALKING_UPSTAIRS (43). SITTING was predicted as STANDING in 113 windows, and STANDING was predicted as SITTING in 35 windows. The matrix supports the macro metrics: a single overall accuracy value conceals different class-level error patterns.')
conf=[
('WALKING',483,4,9,0,0,0),
('WALK UP',43,420,8,0,0,0),
('WALK DOWN',61,43,316,0,0,0),
('SITTING',0,1,0,374,113,3),
('STANDING',0,0,0,35,497,0),
('LAYING',0,0,0,14,9,514),
]
doc.add_page_break()
add_table(['Actual ↓ / Predicted →','Walk','Upstairs','Downstairs','Sitting','Standing','Laying'],conf,[1.62,.74,.9,1.0,.82,.88,.78],7.4)
p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_after=Pt(8)
r=p.add_run('Table 4. Confusion matrix for full-feature KNN; cell counts are test windows.'); r.italic=True; r.font.size=Pt(8)

# 6 discussion
doc.add_heading('6 Discussion', level=1)
doc.add_heading('6.1 Interpretation', level=2)
para('The main result is a clear tradeoff: the six means preserve a compact, understandable input but are insufficient for strong classification on this subject-disjoint test set. The full UCI feature vector contains richer time- and frequency-domain summaries of the motion signals, which help the classifiers distinguish activity patterns. Because both classifiers improved substantially under the same feature expansion, representation choice mattered more than the small difference between KNN and the depth-limited tree in this experiment.')
para('The full-feature KNN exceeded the tree by 1.53 percentage points in accuracy and 1.40 points in macro F1. This is a modest advantage, not evidence that KNN is universally better. The tree remains useful for producing transparent decision rules, but the depth limit may constrain its fit. A future study should tune both models using validation data while preserving the held-out subjects for one final evaluation.')
doc.add_heading('6.2 Relation to prior work', level=2)
para('The UCI HAR authors released a participant-separated benchmark and reported a support-vector-machine study, whereas this paper compares two different classical classifiers and isolates the effect of reducing the released feature vector [1], [2]. More recent work argues that subject and dataset shifts need explicit evaluation because model performance can change with the user, sensor, placement, and protocol [7]. Our results address only the supplied UCI split; they do not establish transfer to another phone, sensor placement, video camera, or exercise population.')
para('Camera pose estimation supplies an engineering foundation for interactive fitness tools [5], [6], but this project’s rep counter uses hand-coded geometric thresholds and has not been compared against human annotations. The benchmark’s strong full-feature sensor result cannot be used as evidence that the webcam counter is accurate.')
doc.add_heading('6.3 Limitations', level=2)
for s in [
'The benchmark covers six daily activities, not squats, jumping jacks, exercise quality, or personalized coaching.',
'The six-feature result uses only mean body-acceleration and gyroscope values; alternative compact feature sets were not searched.',
'Only one official train/test split and one fixed hyperparameter setting were evaluated. No confidence intervals, repeated-seed analysis, or statistical significance test was computed.',
'No fit time, inference latency, memory use, energy use, or live frame rate was measured, so the models cannot be ranked for deployment efficiency.',
'The labeled webcam file contains 38 squat windows and no other class. It cannot support training or evaluation of a multi-class video model.',
'Rep-count thresholds were not validated against manual counts, and the system may fail under occlusion, poor framing, unusual camera angles, or movement styles outside its assumptions.'
]: bullet(s)
doc.add_heading('6.4 Future work', level=2)
para('The next study should collect consented webcam clips from multiple participants and record activity labels and manual rep counts. Training and evaluation must be separated by participant and recording session, not by overlapping pose windows, to avoid near-duplicate leakage. The evaluation should report class-wise precision, recall, and F1 for activity recognition; rep-count mean absolute error and missed/false repetition counts; and latency measured on named hardware. Additional compact feature sets should be selected using training data only and tested once on the held-out participants. Cross-camera and cross-environment testing would then reveal whether the local coaching workflow generalizes beyond the recording setup.')

# 7 conclusion
doc.add_heading('7 Conclusion', level=1)
para('On the official UCI HAR participant split, KNN with all 561 features reached 88.36% accuracy and 88.05% macro F1, compared with 55.38% and 54.64% when restricted to six mean inertial features. The decision tree showed the same pattern. This feature-reduction experiment demonstrates that very small input size came with a large performance cost for the chosen models. The project’s camera coach shows how MediaPipe landmarks can drive live pose visualization and rule-based rep counting, but its available labeled clips are inadequate for a valid video classifier evaluation. The practical takeaway is to retain the benchmark and prototype as separate evidence streams until a multi-participant exercise dataset and rep-count validation are completed.')

# 8 reproducibility appendix
doc.add_heading('8 Reproducibility Appendix', level=1)
doc.add_heading('8.1 Model settings', level=2)
add_table(['Component','Setting'],[
('Dataset split','UCI HAR official 7,352 train / 2,947 test; participants disjoint'),
('Compact features','Six means: body acceleration X/Y/Z and body gyroscope X/Y/Z'),
('Full features','All 561 released UCI HAR feature columns'),
('KNN','k = 5; uniform vote; Euclidean distance; StandardScaler fitted on train'),
('Decision Tree','Gini criterion; max_depth = 8; random_state = 42; no scaling'),
('Reported metrics','Accuracy; macro precision, recall, and F1; confusion matrix'),
('Code paths','activity_classifier.py; data/UCI HAR Dataset/'),
],[1.5,4.95],8.5)
doc.add_heading('8.2 Feature reduction calculation', level=2)
para('Feature fraction retained = 6 / 561 = 0.010695. Feature reduction = 1 - (6 / 561) = 0.989305, or 98.93%. KNN accuracy change = 88.36% - 55.38% = 32.98 percentage points. Decision-tree accuracy change = 86.83% - 53.10% = 33.73 percentage points.')
doc.add_heading('8.3 Data and code statement', level=2)
para('The sensor benchmark is the UCI HAR dataset identified in References [1] and [2]. Project code includes the scripts and dataset directory listed above. The optional video model requires labeled clips for at least two activities; the current 38-window squat-only file was not used to report model performance. No private camera recordings were included in the quantitative benchmark.')

# 9 references
doc.add_heading('9 References', level=1)
refs=[
'[1] D. Anguita, A. Ghio, L. Oneto, X. Parra, and J. L. Reyes-Ortiz, “A public domain dataset for human activity recognition using smartphones,” in Proc. 21st European Symposium on Artificial Neural Networks, Computational Intelligence and Machine Learning (ESANN), Bruges, Belgium, 2013, pp. 437–442.',
'[2] J. L. Reyes-Ortiz, D. Anguita, A. Ghio, L. Oneto, and X. Parra, “Human Activity Recognition Using Smartphones,” UCI Machine Learning Repository, 2013. doi: 10.24432/C54S4K.',
'[3] T. M. Cover and P. E. Hart, “Nearest neighbor pattern classification,” IEEE Transactions on Information Theory, vol. 13, no. 1, pp. 21–27, 1967. doi: 10.1109/TIT.1967.1053964.',
'[4] L. Breiman, J. H. Friedman, R. A. Olshen, and C. J. Stone, Classification and Regression Trees. Belmont, CA, USA: Wadsworth, 1984.',
'[5] V. Bazarevsky, I. Grishchenko, K. Raveendran, T. Zhu, F. Zhang, and M. Grundmann, “BlazePose: On-device real-time body pose tracking,” arXiv:2006.10204, 2020. doi: 10.48550/arXiv.2006.10204.',
'[6] I. Grishchenko et al., “BlazePose GHUM Holistic: Real-time 3D human landmarks and pose estimation,” arXiv:2206.11678, 2022. doi: 10.48550/arXiv.2206.11678.',
'[7] O. Napoli, D. Duarte, P. Alves, D. H. Palo Soto, H. E. de Oliveira, A. Rocha, L. Boccato, and E. Borin, “A benchmark for domain adaptation and generalization in smartphone-based human activity recognition,” Scientific Data, vol. 11, art. 1192, 2024. doi: 10.1038/s41597-024-03951-4.',
'[8] F. Pedregosa et al., “Scikit-learn: Machine learning in Python,” Journal of Machine Learning Research, vol. 12, pp. 2825–2830, 2011.'
]
for ref in refs:
    p=doc.add_paragraph(); p.paragraph_format.left_indent=Inches(.27); p.paragraph_format.first_line_indent=Inches(-.27); p.paragraph_format.space_after=Pt(2); rr=p.add_run(ref); rr.font.size=Pt(8.5)

# Hyperlink DOI text in reference strings by adding click-through URLs to key entries.
# Keep visible citation text readable and deterministic in print.

doc.core_properties.title='Feature Dimensionality in Subject Disjoint Smartphone Activity Recognition'
doc.core_properties.subject='Comparative HAR benchmark and camera-based fitness prototype research paper'
doc.core_properties.author=''
doc.core_properties.keywords='human activity recognition, KNN, decision tree, UCI HAR, pose estimation'
output=OUT/'Fitness_Activity_Classification_Research_Paper.docx'
doc.save(output)
print(output)
