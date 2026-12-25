"""Build the final report deck on top of the course template (report/template.pptx).

    python report/make_figures.py      # once, needs data/raw_videos
    python report/build_report.py      # -> report/final_report.pptx

Template slides: 1 cover, 2 contents, 3-6 section slides (01-04), 7 closing.
The first slide of each section is the template's own section slide; further slides of
the section are copies of its header (layout 1_slide_CAU_empty + 'Final Project · Report' +
section title + slide-number field), inserted right after it.
"""
import copy
from pathlib import Path

from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION, XL_LABEL_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

HERE = Path(__file__).resolve().parent
A = HERE / "assets"
TEMPLATE = HERE / "template.pptx"
OUT = HERE / "final_report.pptx"

FONT = "맑은 고딕"
BLUE = RGBColor(0x00, 0x6C, 0xB8)
TEAL = RGBColor(0x6F, 0xD6, 0xC6)
DARK = RGBColor(0x45, 0x45, 0x45)
GRAY = RGBColor(0x7A, 0x87, 0x94)
LIGHT = RGBColor(0xEC, 0xF4, 0xFB)
LINE = RGBColor(0xC9, 0xD6, 0xE3)
GREEN = RGBColor(0x2E, 0x9E, 0x4F)
RED = RGBColor(0xD6, 0x33, 0x33)
ORANGE = RGBColor(0xE8, 0x8A, 0x1A)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
NOTE = RGBColor(0xFF, 0xF4, 0xC2)

prs = Presentation(str(TEMPLATE))
SLIDES = list(prs.slides)
S_COVER, S_CONTENTS, S_DATASET, S_MODEL, S_ANALYSIS, S_REPRO, S_END = SLIDES
# header shapes of each section slide, saved before any content is added
HEADERS = {sl.slide_id: [copy.deepcopy(sh._element) for sh in sl.shapes
                         if sh.is_placeholder or sh.name in ("TextBox 5", "TextBox 6")]
           for sl in SLIDES[2:6]}


# ----------------------------------------------------------------------------- helpers
def runs_to(p, parts, size, color=DARK, bold=False):
    """parts: str or list of str / (str, {bold, color, size})"""
    if isinstance(parts, str):
        parts = [parts]
    for part in parts:
        text, opt = (part, {}) if isinstance(part, str) else part
        r = p.add_run()
        r.text = text
        f = r.font
        f.name = FONT
        f.size = Pt(opt.get("size", size))
        f.bold = opt.get("bold", bold)
        f.color.rgb = opt.get("color", color)


def text(slide, x, y, w, h, paras, size=14, color=DARK, bold=False, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, space=4, bullet=False, margin=0.0):
    """paras: list of paragraphs; each a str or list of runs (see runs_to)."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    for side in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, side, Inches(margin))
    if isinstance(paras, str):
        paras = [paras]
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(space)
        if bullet:
            para = [("• ", {"color": BLUE, "bold": True})] + ([para] if isinstance(para, str) else list(para))
        runs_to(p, para, size, color, bold)
    return tb


def box(slide, x, y, w, h, fill=LIGHT, line=None, shape=MSO_SHAPE.RECTANGLE):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    if line is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = line
        s.line.width = Pt(1)
    s.shadow.inherit = False
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = min(0.5, 0.12 / min(w, h))   # ~0.12 inch corner radius
    return s


def picture(slide, path, x, y, w=None, h=None, border=None):
    pic = slide.shapes.add_picture(str(path), Inches(x), Inches(y),
                                   Inches(w) if w else None, Inches(h) if h else None)
    if border is not None:
        pic.line.color.rgb = border
        pic.line.width = Pt(2.5)
    return pic


def table(slide, x, y, w, rows, col_w, size=12, row_h=0.36, header_fill=BLUE):
    nr, nc = len(rows), len(rows[0])
    gt = slide.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(w), Inches(row_h * nr))
    t = gt.table
    for j, cw in enumerate(col_w):
        t.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        t.rows[i].height = Inches(row_h)
        for j, val in enumerate(row):
            c = t.cell(i, j)
            c.margin_left = c.margin_right = Inches(0.08)
            c.margin_top = c.margin_bottom = Inches(0.04)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = c.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            if i == 0:
                runs_to(p, val, size, WHITE, True)
                c.fill.solid()
                c.fill.fore_color.rgb = header_fill
            else:
                runs_to(p, val, size, DARK)
                c.fill.solid()
                c.fill.fore_color.rgb = WHITE if i % 2 else LIGHT
    return gt


def move_after(slide, ref):
    """Move slide to just after ref in the slide order."""
    lst = prs.slides._sldIdLst
    ids = list(lst)
    el = ids[[x.rId for x in ids].index(prs.part.relate_to(slide.part, "http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide"))]
    ref_el = ids[[x.rId for x in ids].index(prs.part.relate_to(ref.part, "http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide"))]
    lst.remove(el)
    ref_el.addnext(el)


def copy_header(src):
    """New slide with the same layout and header shapes (text boxes + slide number) as src."""
    s = prs.slides.add_slide(src.slide_layout)
    for ph in list(s.placeholders):          # drop auto-created placeholders
        ph._element.getparent().remove(ph._element)
    for el in HEADERS[src.slide_id]:
        s.shapes._spTree.append(copy.deepcopy(el))
    return s


def message(slide, msg, y=1.55):
    """One-line key message of the slide."""
    text(slide, 0.5, y, 12.3, 0.5, msg, 20, DARK, bold=True)


_last = {}


def section_slide(section, msg):
    """First call per section fills the template's section slide; later calls add copies after it."""
    if section.slide_id not in _last:
        s = section
    else:
        s = copy_header(section)
        move_after(s, _last[section.slide_id])
    _last[section.slide_id] = s
    message(s, msg)
    return s


DATASET = S_DATASET


# ----------------------------------------------------------------------------- cover + contents
def cover():
    s = S_COVER
    text(s, 0.74, 4.45, 11, 0.5, "Human Action Recognition: 야구 스윙 · 태권도 · K-pop 댄스", 22, WHITE)
    text(s, 0.74, 5.1, 11, 0.4, "MediaPipe 3D 키포인트 + PyTorch 분류기", 16, WHITE)
    text(s, 0.74, 6.3, 6, 0.4, "이름 · 학번", 16, WHITE)


# ----------------------------------------------------------------------------- 01 dataset
def ds_problem():
    s = section_slide(DATASET, "3D 관절 좌표만으로 ‘어떤 종목의 동작인가’를 구분한다")
    # left: why
    text(s, 0.5, 2.25, 4.6, 0.4, "왜 이 문제인가", 16, BLUE, bold=True)
    text(s, 0.5, 2.7, 4.6, 3.2, [
        ["세 동작은 몸을 쓰는 방식이 다르다. ", ("스윙", {"bold": True}), "은 몸통 회전이 한 번에 터지고, ",
         ("태권도", {"bold": True}), "는 다리를 높이 드는 짧고 강한 타격, ", ("댄스", {"bold": True}), "는 리듬에 맞춘 연속 동작이다."],
        "사람 눈에는 뚜렷한 이 차이가 배경·옷·도구 없이 관절 33개의 움직임만으로도 구분되는지, 구분되지 않는다면 어디서 헷갈리는지 확인하고 싶었다.",
        "활용: 스포츠·무술 동작 코칭, 숏폼 영상 자동 태깅, XR 아바타 동작 입력",
    ], 14, bullet=True, space=8)
    text(s, 0.5, 5.2, 4.6, 0.4, "왜 이 라벨인가", 16, BLUE, bold=True)
    text(s, 0.5, 5.6, 4.6, 1.2, [
        "품새/발차기, 곡마다의 안무처럼 하위 동작으로 나누면 클래스당 영상이 5개 미만이 된다. 질문이 ‘어떤 종목인가’이므로 종목 단위로 라벨을 붙였다."],
        13, color=DARK, space=4)
    # right: three class cards
    cards = [("baseball", "ex_baseball.png", "배트를 든 타격 스윙 한 번과 그 전후 자세", "스탠스 → 스트라이드 → 스윙 → 팔로스루"),
             ("taekwondo", "ex_taekwondo.png", "품새, 발차기, 지르기", "세부 기술을 나누지 않고 모두 taekwondo"),
             ("dance", "ex_dance.png", "K-pop 댄스 챌린지 안무", "노래·안무가 달라도 모두 dance")]
    x0, cw, gap = 5.45, 2.35, 0.17
    for k, (name, img, rule, detail) in enumerate(cards):
        x = x0 + k * (cw + gap)
        box(s, x, 2.25, cw, 5.0, fill=LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
        picture(s, A / img, x + 0.12, 2.37, w=cw - 0.24)
        text(s, x + 0.15, 5.6, cw - 0.3, 0.4, name, 17, BLUE, bold=True)
        text(s, x + 0.15, 6.0, cw - 0.3, 0.6, rule, 12, DARK, bold=True, space=2)
        text(s, x + 0.15, 6.6, cw - 0.3, 0.6, detail, 11, GRAY)
    text(s, 5.45, 7.27, 7.4, 0.2, "파란 선: MediaPipe가 추적한 관절 (학습 영상 pT1-hxoraqs, FKAjfdRjy9M, 4WPjpfNBbT8)", 9, GRAY)


def ds_ambiguous():
    s = section_slide(DATASET, "애매한 구간: 대기 자세는 포함하고, 동작과 무관한 장면은 잘라냈다")
    rows = [["구간", "처리", "이유"],
            ["동작 전 대기 자세\n(타격 전 스탠스, 태권도 준비 자세, 안무 시작 전 정지)", [("그 클래스로 포함", {"bold": True, "color": GREEN})],
             "쇼츠는 대부분 10~30초라, 잘라내면 30프레임 윈도우가 너무 적게 남는다. 대기 자세에도 종목 고유의 모습(배트를 든 스탠스 등)이 있다."],
            ["동작과 무관한 장면\n(설명, 공 줍기, 걸어 나가기, 자막만 있는 화면)", [("잘라냄", {"bold": True, "color": RED})],
             "어느 클래스의 동작도 아니다. 남겨 두면 모델이 서 있는 자세나 말하는 모습을 그 클래스로 외운다."],
            ["다른 사람·다른 종목이 섞인 장면\n(편집 영상 속 MMA·킥복싱 시합, 다른 경기 영상)", [("잘라냄", {"bold": True, "color": RED})],
             "추적 대상이 바뀌거나, 라벨과 다른 동작이 들어간다."]]
    table(s, 0.5, 2.2, 12.33, rows, [3.9, 1.6, 6.83], size=12, row_h=0.62)
    picture(s, A / "exclude_r2iF.png", 0.5, 4.95, w=8.6)
    text(s, 9.35, 4.95, 3.5, 2.3, [
        [("예: r2iFxoivzk0 (태권도, 59초)", {"bold": True})],
        [("■ ", {"color": GREEN}), "유지  ", ("■ ", {"color": RED}), "제외 (흐리게 표시)"],
        "설명 장면, 다른 경기 영상, 발 클로즈업을 잘라 검출 3,442프레임 중 1,851프레임만 사용했다.",
        "자른 앞뒤를 이으면 없는 동작이 생기므로, 끊긴 곳에서 구간을 나누고 윈도우는 구간 안에서만 만든다.",
    ], 12, space=6)
    text(s, 0.5, 7.12, 12.3, 0.3,
         "방법: 영상마다 1초 간격 썸네일(contact sheet)을 보고 data/sources.csv의 exclude 열에 시간 구간을 적는다 (예: 10-20; 58-end). p1_2가 그 프레임을 버린다.",
         11, GRAY)


def ds_acquisition():
    s = section_slide(DATASET, "데이터 획득: YouTube Shorts 21개, 다운로드부터 막혔다")
    # left: facts
    stats = [("21", "영상 (클래스당 7)"), ("15 / 6", "학습·검증 / 테스트"), ("94~100%", "자세 검출률")]
    for k, (big, small) in enumerate(stats):
        x = 0.5 + k * 2.1
        text(s, x, 2.2, 2.0, 0.6, big, 28, BLUE, bold=True)
        text(s, x, 2.8, 2.0, 0.4, small, 12, GRAY)
    text(s, 0.5, 3.45, 6.1, 0.4, "고른 기준", 16, BLUE, bold=True)
    text(s, 0.5, 3.85, 6.1, 1.2, [
        "고정 카메라, 전신이 보임, 한 사람, 장면 전환 없음",
        "야구는 측면, 태권도·댄스는 정면 위주. 수행자·장소·업로더가 영상마다 다르게",
    ], 13, bullet=True, space=4)
    text(s, 0.5, 4.75, 6.1, 0.4, "부딪힌 문제와 해결", 16, BLUE, bold=True)
    rows = [["문제", "해결"],
            ["YouTube가 영상+소리 합본 스트림을 주지 않아 다운로드 전부 실패", "소리 없는 H.264 mp4(최대 720p)를 받도록 변경. 키포인트에 소리는 필요 없다"],
            ["테스트 후보 2개가 비공개·삭제됨", "예비 후보로 교체 (아래 슬라이드)"],
            ["제목이 같은 영상이 덮어써질 수 있음", "파일 이름에 영상 ID를 붙임"]]
    table(s, 0.5, 5.15, 6.1, rows, [2.75, 3.35], size=11, row_h=0.5)
    # right: pipeline flow
    text(s, 7.05, 2.2, 5.8, 0.4, "수집 파이프라인", 16, BLUE, bold=True)
    steps = [("sources.csv", "URL · 클래스 · 학습/테스트 · 제외 구간"),
             ("p1  다운로드 + MediaPipe Pose", "영상마다 3D world landmarks 33개 (미터)"),
             ("keypoint_index.csv", "제목 · 업로더 · fps · 검출률 기록"),
             ("contact sheet 확인", "1초 간격 썸네일로 추적 대상·무관 장면 확인"),
             ("p1_2  전처리  →  p2  윈도우·분할", "30프레임 윈도우, 영상 단위 분할")]
    for k, (t1, t2) in enumerate(steps):
        y = 2.7 + k * 0.92
        highlight = k == 3
        box(s, 7.05, y, 5.78, 0.7, fill=BLUE if highlight else LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
        text(s, 7.25, y + 0.06, 5.4, 0.3, t1, 13, WHITE if highlight else BLUE, bold=True)
        text(s, 7.25, y + 0.36, 5.4, 0.3, t2, 11, WHITE if highlight else DARK)
        if k < len(steps) - 1:
            a = s.shapes.add_shape(MSO_SHAPE.DOWN_ARROW, Inches(9.84), Inches(y + 0.72), Inches(0.2), Inches(0.18))
            a.fill.solid()
            a.fill.fore_color.rgb = LINE
            a.line.fill.background()
    text(s, 7.05, 7.3, 5.8, 0.2, "파란 칸: 처음 계획에 없었지만 다음 슬라이드의 문제 때문에 추가한 단계", 10, GRAY)


def ds_wrong_person():
    s = section_slide(DATASET, "검출률이 높아도 ‘원하는 사람’을 잡은 것은 아니었다")
    picture(s, A / "wrong_X3c.png", 0.5, 2.2, h=3.6, border=RED)
    picture(s, A / "wrong_pkAM.png", 2.75, 2.2, h=3.6, border=RED)
    text(s, 0.5, 5.9, 4.3, 1.4, [
        [("빨간 선 = MediaPipe가 추적한 사람", {"bold": True, "color": RED})],
        "왼쪽 X3cHQHJwZLA: 뒤의 타자(아이)가 아니라 앞에서 공을 던져 주는 사람",
        "오른쪽 pkAMjIyeEFA: 스윙 전까지 타자 뒤의 심판",
    ], 11, space=3)
    rows = [["영상", "확인한 문제", "처리"],
            ["X3cHQHJwZLA (baseball 학습)", "공 던져 주는 사람을 추적 (검출률 높음)", "CWyf7zmhPCc로 교체"],
            ["0L6EJO7YN48 (baseball 테스트)", "75초 내내 화이트보드 설명, 타격 없음 (상반신 검출 99%)", "V7vHYfspb6o로 교체"],
            ["V7vHYfspb6o (baseball 테스트)", "대부분 말하는 장면, 타격 약 4초 (윈도우 3개)", "pkAMjIyeEFA로 교체"],
            ["pkAMjIyeEFA (baseball 테스트)", "MLB 중계, 스윙 전에는 심판을 추적", "VRpIcr6RI3A로 교체"],
            ["VRpIcr6RI3A (baseball 테스트)", "35초부터 던져 주는 사람 시점으로 바뀜", "35초 이후 제외"],
            ["zR4_JUt332M, DioMg5mZdkM (태권도 학습)", "편집 영상에 2인 시합 장면이 섞임", "시합 장면 제외"]]
    table(s, 5.15, 2.2, 7.68, rows, [2.55, 3.43, 1.7], size=11, row_h=0.5)
    box(s, 5.15, 5.95, 7.68, 1.3, fill=LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    text(s, 5.35, 6.03, 7.3, 1.2, [
        [("배운 점", {"bold": True, "color": BLUE})],
        "검출률은 ‘누군가를 잡았는가’만 알려 준다. 여러 사람이 나오면 MediaPipe는 화면에 크게 보이는 사람을 잡는 경향이 있어서, "
        "영상마다 썸네일과 2D 관절을 직접 그려 추적 대상을 확인하는 단계를 파이프라인에 넣었다.",
    ], 12, space=3)


def ds_preprocess():
    s = section_slide(DATASET, "전처리: 단계마다 해결하려는 문제가 있다")
    rows = [["단계", "어디서", "해결하려는 문제"],
            ["MediaPipe world landmarks (미터, 엉덩이 중심 원점)", "p1", "화면 속 위치·크기, 카메라 거리의 영향을 없앤다"],
            ["영상마다 새 Pose 객체", "p1", "앞 영상의 추적 상태가 다음 영상 첫 프레임에 섞이지 않게 한다"],
            ["무관한 장면 제외 (exclude)", "p1_2", "동작이 아닌 장면이 라벨을 오염시키는 문제"],
            ["높이 보정: 매 프레임 낮은 발을 y=0 (베이스라인)", "p1_2", "추적이 위아래로 떠다니는 문제. 대신 점프 높이 정보가 사라진다"],
            ["구간 분할: 프레임이 5개 넘게 끊기면 새 구간", "p1_2", "잘라낸 곳이나 검출이 오래 끊긴 곳을 가로지르는 윈도우를 막는다"],
            ["30프레임 윈도우, 15프레임 간격 (50% 겹침)", "p2", "약 1초 단위로 동작을 본다. 짧은 쇼츠에서도 윈도우 수를 확보한다"],
            ["영상 단위 학습·검증 분할 (seed 42)", "p2", "같은 영상의 비슷한 윈도우가 학습과 검증에 함께 들어가 점수가 부풀려지는 문제"]]
    table(s, 0.5, 2.2, 12.33, rows, [4.6, 0.9, 6.83], size=12, row_h=0.5)
    box(s, 0.5, 6.35, 12.33, 0.75, fill=LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    text(s, 0.7, 6.42, 12.0, 0.65, [
        [("남겨 둔 문제 → 02 실험에서 다룸  ", {"bold": True, "color": BLUE}),
         "몸 방향이 영상마다 다르다(야구 측면, 품새 영상은 카메라가 돌며 촬영) → E1 몸 방향·크기 정규화.  "
         "fps가 25/30/60으로 섞여 30프레임이 덮는 시간이 0.5~1.2초로 다르다 → E2 30fps 재샘플링.  "
         "슬로모션 영상 2개(QU2SgCoVWOs, CWyf7zmhPCc)는 그대로 둠."],
    ], 12, space=2)


def ds_split():
    s = section_slide(DATASET, "구성과 분할: 테스트 영상은 사람·장소·업로더가 학습과 겹치지 않는다")
    cd = CategoryChartData()
    cd.categories = ["baseball", "dance", "taekwondo"]
    cd.add_series("학습 (4개 영상)", (180, 279, 207))
    cd.add_series("검증 (1개)", (61, 82, 113))
    cd.add_series("테스트 (2개)", (72, 132, 182))
    gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.5), Inches(2.45), Inches(5.6), Inches(3.6), cd)
    ch = gf.chart
    ch.has_legend = True
    ch.legend.position = XL_LEGEND_POSITION.BOTTOM
    ch.legend.include_in_layout = False
    ch.legend.font.size = Pt(11)
    ch.legend.font.name = FONT
    for ser, col in zip(ch.series, (BLUE, RGBColor(0x8F, 0xBE, 0xE6), ORANGE)):
        ser.format.fill.solid()
        ser.format.fill.fore_color.rgb = col
    pl = ch.plots[0]
    pl.gap_width = 60
    pl.has_data_labels = True
    pl.data_labels.font.size = Pt(10)
    pl.data_labels.font.name = FONT
    pl.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
    ch.value_axis.visible = False
    ch.value_axis.has_major_gridlines = False
    ch.category_axis.tick_labels.font.size = Pt(12)
    ch.category_axis.tick_labels.font.name = FONT
    text(s, 0.5, 2.15, 5.6, 0.35, "클래스별 윈도우 수 (30프레임, 원본 fps 기준)", 13, BLUE, bold=True)
    text(s, 0.5, 6.15, 5.6, 1.1, [
        "학습 666 / 검증 256 / 테스트 386 윈도우",
        "학습·검증은 클래스마다 영상 5개를 4:1로 나눴다. 테스트 6개는 수집 단계에서 미리 정해 따로 보관했고, 학습과 검증에 쓰지 않았다.",
    ], 11, color=DARK, space=3)
    # right: independence
    text(s, 6.55, 2.15, 6.3, 0.35, "테스트 독립성 확인", 16, BLUE, bold=True)
    text(s, 6.55, 2.55, 6.3, 2.3, [
        ["keypoint_index.csv의 업로더·채널 ID로 학습·검증과 테스트를 비교했다. 처음 목록에서 ", ("2건이 겹쳤다", {"bold": True}), "."],
        "dance: dancingintheshed (학습 XpQHq20-Mz8 ↔ 테스트 ngJs1y5GmCA, 같은 사람)",
        "taekwondo: Amine Sarhani (학습 DioMg5mZdkM ↔ 테스트 2개, 같은 사람·도장·샌드백)",
        [("테스트 쪽을 교체했다. ", {"bold": True}),
         "같은 사람·장소가 학습에 있으면 모델이 동작 대신 사람이나 배경을 외워 맞힐 수 있고, 그러면 처음 보는 입력에 대한 성능보다 점수가 좋게 나온다."],
        [("교체 후 학습과 테스트에 함께 나오는 업로더는 0명", {"bold": True, "color": BLUE}),
         ". 품새 테스트 BLlr1nDFgrM은 학습의 태극 8장 영상과 수행자·도장이 다른 것을 눈으로 확인했다."],
    ], 12, bullet=True, space=5)
    box(s, 6.55, 5.6, 6.28, 1.65, fill=NOTE, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    text(s, 6.72, 5.66, 6.0, 1.55, [
        [("직접 촬영하지 않은 이유 ", {"bold": True}), ("(초안: 본인 상황에 맞게 수정)", {"color": GRAY, "size": 10})],
        "야구 타격과 태권도 품새를 전신이 보이게 찍으려면 장소(타격장·도장)와 수행자가 필요한데 구하기 어려웠다. 대신 학습과 업로더·사람·장소가 다른 공개 영상을 골랐다.",
        [("남은 한계: ", {"bold": True}),
         "XWM_sgq8neQ는 모음 채널(숏코어) 영상이라 원래 수행자가 학습에 있는지 업로더로는 확인할 수 없다. 학습 3TC5M9_n1Mc와 검증 hc77Ywp5_Hg는 같은 업로더다."],
    ], 11, space=3)


# ----------------------------------------------------------------------------- shared bits
CODE_BG = RGBColor(0x26, 0x32, 0x38)
CODE_FG = RGBColor(0xE6, 0xEA, 0xED)
CODE_CM = RGBColor(0x8A, 0x9B, 0xA8)


def code(slide, x, y, w, h, lines, size=11):
    box(slide, x, y, w, h, fill=CODE_BG, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    paras = [[(ln, {"color": CODE_CM if ln.lstrip().startswith("#") else CODE_FG})] for ln in lines]
    tb = text(slide, x + 0.2, y + 0.15, w - 0.4, h - 0.3, paras, size, space=1)
    for p in tb.text_frame.paragraphs:
        for r in p.runs:
            r.font.name = "Consolas"
    return tb


def callout(slide, x, y, w, h, title, body, size=12, fill=LIGHT):
    box(slide, x, y, w, h, fill=fill, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    paras = [[(title, {"bold": True, "color": BLUE})]] + (body if isinstance(body, list) else [body])
    text(slide, x + 0.2, y + 0.1, w - 0.4, h - 0.2, paras, size, space=4)


def chip(slide, x, y, w, h, title, sub, fill=LIGHT, fg=BLUE, sub_fg=DARK):
    box(slide, x, y, w, h, fill=fill, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    text(slide, x + 0.12, y + 0.08, w - 0.24, 0.35, title, 14, fg, bold=True)
    text(slide, x + 0.12, y + 0.45, w - 0.24, h - 0.5, sub, 11, sub_fg, space=2)


def arrow_right(slide, x, y, w=0.3, h=0.25):
    a = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x), Inches(y), Inches(w), Inches(h))
    a.fill.solid()
    a.fill.fore_color.rgb = LINE
    a.line.fill.background()


# summary numbers (results/experiments/summary.md, 3 seeds)
EXP = [  # name, change, val, test_win, test_vid, d2t, best_epoch
    ("E0", "베이스라인", "0.733 ± 0.026", "0.734 ± 0.085", "0.778 ± 0.096", "0.442 ± 0.278", "4.3"),
    ("E1", "몸 방향·크기 정규화", "0.738 ± 0.020", "0.765 ± 0.026", "0.889 ± 0.096", "0.346 ± 0.019", "22.0"),
    ("E2", "+ 30fps 통일", "0.746 ± 0.021", "0.742 ± 0.065", "0.778 ± 0.096", "0.273 ± 0.197", "11.0"),
    ("E3", "+ 속도 입력", "0.609 ± 0.019", "0.604 ± 0.039", "0.833 ± 0.000", "0.134 ± 0.012", "4.3"),
    ("E4", "+ 1D CNN", "0.707 ± 0.030", "0.621 ± 0.153", "0.667 ± 0.167", "0.083 ± 0.087", "2.0"),
]


# ----------------------------------------------------------------------------- 02 model & experiments
def mx_fundamentals():
    s = section_slide(S_MODEL, "입력 (N, 30, 99) → 윈도우별 정규화 → 베이스라인과 같은 MLP")
    text(s, 0.5, 2.15, 7.0, 0.4, "입력 텐서와 최종 모델", 16, BLUE, bold=True)
    steps = [("1프레임", "MediaPipe\n33관절 × xyz\n= 99"),
             ("윈도우", "30프레임 ≈ 1초\n15프레임 간격\n(N, 30, 99)"),
             ("정규화 (E1)", "몸 방향 회전\n골반 중심 이동\n몸통 길이로 나눔"),
             ("MLP", "2970 → 128\n→ 64 → 3, ReLU\n파라미터 38.9만")]
    for k, (t1, t2) in enumerate(steps):
        x = 0.5 + k * 1.78
        chip(s, x, 2.6, 1.55, 1.55, t1, t2, fill=BLUE if k == 2 else LIGHT,
             fg=WHITE if k == 2 else BLUE, sub_fg=WHITE if k == 2 else DARK)
        if k < 3:
            arrow_right(s, x + 1.56, 3.25, 0.2, 0.22)
    text(s, 0.5, 4.3, 7.0, 0.3, "파란 칸이 베이스라인에서 바뀐 유일한 부분이다. 출력은 3클래스 로짓이고, 영상 단위 판정은 윈도우 확률의 평균으로 한다.", 11, GRAY)
    text(s, 0.5, 4.85, 7.0, 0.4, "평가 방법", 16, BLUE, bold=True)
    text(s, 0.5, 5.25, 7.0, 2.0, [
        [("윈도우 정확도", {"bold": True}), "(1초 단위)와 ", ("영상 정확도", {"bold": True}), "(테스트 영상 6개)를 함께 본다."],
        [("dance→taekwondo 비율", {"bold": True}), ": dance 테스트 윈도우 중 taekwondo로 예측한 비율. E0에서 가장 큰 오류라 실험마다 추적했다."],
        [("시드 3개(0·1·2) 평균 ± 표준편차", {"bold": True}), ". seed 42 한 번 실행에서 학습 영상 1개만 바꿔도 dance 정확도가 80% → 33%로 흔들려, 한 번의 결과로는 차이와 우연을 구분할 수 없었다. 데이터 분할은 고정."],
    ], 12, bullet=True, space=5)
    rows = [["하이퍼파라미터", "값"],
            ["손실 / 옵티마이저", "Cross-entropy / Adam"],
            ["학습률 · 배치 · epoch", "0.001 · 16 · 30"],
            ["체크포인트 선택", "검증 정확도가 가장 높은 epoch"],
            ["입력 정규화", "body (E1), 베이스라인은 none"],
            ["최종 시드 선택", "E1 시드 0·1·2 중 검증 최고 → 1"],
            ["실행 환경", "CPU, Python 3.9, PyTorch 2.8"]]
    table(s, 7.85, 2.2, 4.98, rows, [2.0, 2.98], size=11, row_h=0.48)
    callout(s, 7.85, 5.85, 4.98, 1.2, "베이스라인과 다른 점",
            ["학습 과정·구조·하이퍼파라미터는 제공된 베이스라인과 같다. 입력 정규화 한 가지만 다르므로, 성능 차이는 그 한 가지에서 온다."], 11)


def mx_story():
    s = section_slide(S_MODEL, "실험 스토리: dance→taekwondo 혼동을 줄이려는 다섯 번의 시도")
    flow = [("E0", "베이스라인", "dance→tkd 0.44\n시드마다 0.15~0.70"),
            ("E1", "몸 정규화", "방향·위치·크기 정규화\n흔들림 감소, 테스트 0.765"),
            ("E2", "30fps 통일", "개선 없음\n속도 실험의 전제"),
            ("E3", "속도 입력", "dance→tkd 0.13\n전체 0.60으로 하락"),
            ("E4", "1D CNN", "바로 과적합\n시드마다 크게 흔들림")]
    for k, (n, t, r) in enumerate(flow):
        x = 0.5 + k * 2.5
        final = n == "E1"
        chip(s, x, 2.2, 2.2, 1.45, f"{n}  {t}", r, fill=BLUE if final else LIGHT,
             fg=WHITE if final else BLUE, sub_fg=WHITE if final else DARK)
        if k < 4:
            arrow_right(s, x + 2.22, 2.8, 0.25, 0.22)
    cd = CategoryChartData()
    cd.categories = [e[0] for e in EXP]
    cd.add_series("테스트 윈도우 정확도", [float(e[3].split()[0]) for e in EXP])
    cd.add_series("dance→taekwondo 비율 (낮을수록 좋음)", [float(e[5].split()[0]) for e in EXP])
    gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.5), Inches(4.0), Inches(6.9), Inches(3.3), cd)
    ch = gf.chart
    ch.has_legend = True
    ch.legend.position = XL_LEGEND_POSITION.BOTTOM
    ch.legend.include_in_layout = False
    ch.legend.font.size = Pt(10)
    ch.legend.font.name = FONT
    for ser, col in zip(ch.series, (BLUE, ORANGE)):
        ser.format.fill.solid()
        ser.format.fill.fore_color.rgb = col
    pl = ch.plots[0]
    pl.gap_width = 70
    pl.has_data_labels = True
    pl.data_labels.font.size = Pt(9)
    pl.data_labels.font.name = FONT
    pl.data_labels.number_format = "0.00"
    pl.data_labels.number_format_is_linked = False
    pl.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
    ch.value_axis.visible = False
    ch.value_axis.has_major_gridlines = False
    ch.value_axis.maximum_scale = 1.0
    ch.value_axis.minimum_scale = 0.0
    ch.category_axis.tick_labels.font.size = Pt(11)
    ch.category_axis.tick_labels.font.name = FONT
    text(s, 7.7, 4.0, 5.13, 3.3, [
        [("최종 모델은 E1", {"bold": True, "color": BLUE})],
        "테스트 윈도우 정확도가 가장 높고(0.765), 시드 간 표준편차가 가장 작다(0.026). 영상 단위로도 6개 중 평균 5.3개를 맞혔다.",
        "E3·E4는 dance→taekwondo를 크게 줄였지만, 대신 taekwondo·baseball을 틀리기 시작해 전체 정확도가 0.60~0.62로 떨어졌다.",
        "막대는 시드 3개의 평균이다. 표준편차를 포함한 표는 다음 두 장에 있다.",
    ], 12, space=7)


def mx_table(rows_data, msg):
    s = section_slide(S_MODEL, msg)
    rows = [["#", "1 진단 (앞 결과의 문제)", "2 바꾼 것 (한 가지)", "3 결과 (시드 3개 평균 ± 표준편차)", "4 해석 · 다음"]] + rows_data
    table(s, 0.5, 2.15, 12.33, rows, [0.5, 2.75, 2.45, 2.9, 3.73], size=10, row_h=0.4)
    return s


def mx_table1():
    mx_table([
        ["E0", "— (기준)", "제공된 베이스라인 MLP, 원본 좌표",
         "검증 0.733 ± 0.026\n테스트 윈도우 0.734 ± 0.085\n영상 0.778 ± 0.096\ndance→tkd 0.442 ± 0.278\nbest epoch 4.3",
         "가장 많이 헷갈린 쌍은 dance→taekwondo이고 시드마다 0.15~0.70으로 흔들린다. 3~5 epoch에 검증 최고점을 찍고 과적합한다. 영상마다 몸이 향하는 방향이 달라(야구 측면, 품새 영상은 카메라가 돎) 동작보다 촬영 방향을 외웠을 수 있다 → E1"],
        ["E1", "dance→tkd가 크고 시드마다 흔들림. 몸 방향·체격 차이에 기댄다고 의심", "윈도우마다 몸 방향 회전(엉덩이 선을 +x로), 골반 중심 이동, 몸통 길이로 나눔",
         "검증 0.738 ± 0.020\n테스트 윈도우 0.765 ± 0.026\n영상 0.889 ± 0.096\ndance→tkd 0.346 ± 0.019\nbest epoch 22.0",
         "줄어든 것은 혼동 자체보다 흔들림이다(표준편차 0.28 → 0.02). 과적합이 늦어지고(4 → 22 epoch) baseball도 0.62 → 0.76. 그래도 dance의 35%가 영상 전체에 고르게 틀린다. 정지 자세로는 품새와 안무가 비슷하니 움직임 정보가 필요하다. 먼저 fps부터 맞춘다 → E2"],
        ["E2", "윈도우 30프레임이 영상에 따라 0.5초(60fps)~1.2초(25fps)로 달라, 속도를 비교할 수 없음", "모든 영상을 30fps로 재샘플링 (구간별 선형 보간)",
         "검증 0.746 ± 0.021\n테스트 윈도우 0.742 ± 0.065\n영상 0.778 ± 0.096\ndance→tkd 0.273 ± 0.197\nbest epoch 11.0",
         "뚜렷한 개선 없음. dance→tkd 평균은 줄었지만 시드별 0.50/0.17/0.15로 흔들려 효과라 말할 수 없다. 60fps 영상의 윈도우가 절반이 되어 테스트 구성도 달라졌다. 속도는 fps에 따라 크기가 달라지므로 30fps를 이후 실험의 전제로 둔다 → E3"],
    ], "실험 표 ①: 진단 → 바꾼 것 → 결과 → 해석·다음")
    s = _last[S_MODEL.slide_id]
    callout(s, 0.5, 6.0, 12.33, 1.25, "실험 규칙",
            ["매 실험은 앞 실험에서 한 가지만 바꿨다. 데이터 분할(seed 42)과 하이퍼파라미터는 고정하고 시드 0·1·2로 3번씩 학습했다. "
             "재현: python scripts/run_experiments.py --exps E0_baseline E1_norm_body E2_fps30 E3_vel E4_cnn1d --seeds 0 1 2"], 11)


def mx_table2():
    s = mx_table([
        ["E3", "E2까지 dance→tkd 0.27~0.35. 정지 자세로는 구분이 안 되니 빠르기로 구분할 수 있는지", "입력에 속도 추가: 프레임 간 차이 × 30 (99 → 198차원)",
         "검증 0.609 ± 0.019\n테스트 윈도우 0.604 ± 0.039\n영상 0.833 ± 0.000\ndance→tkd 0.134 ± 0.012\ntaekwondo 0.530",
         "노린 혼동은 절반으로 줄었다(세 시드 모두 0.12~0.14) → 속도에 정보가 있다. 대신 taekwondo가 baseball·dance로 틀린다(검증 발차기 영상 47%가 baseball). 빠르게 휘두르는 스윙과 발차기는 속도만 보면 비슷하다. 5940차원 MLP가 4 epoch에 과적합 → E4"],
        ["E4", "펼친 MLP는 ‘언제 빨라지는가’를 시점마다 따로 외워야 하고 일찍 과적합", "모델을 1D CNN으로 (Conv1d 2층, 커널 5, 64채널, 시간 평균). 파라미터 1/9",
         "검증 0.707 ± 0.030\n테스트 윈도우 0.621 ± 0.153\n영상 0.667 ± 0.167\ndance→tkd 0.083 ± 0.087\nbest epoch 2.0",
         "더 나빠지고 크게 흔들린다. 학습 정확도는 10 epoch에 1.00, 검증은 0.5로 하락. 시드 1은 영상 6개 중 5개를 baseball로 예측. 파라미터를 줄여도 외워 버리므로 병목은 모델이 아니라 데이터(클래스당 학습 영상 4개)로 본다 → 채택하지 않음"],
    ], "실험 표 ②: 움직임 정보를 넣자 혼동은 줄었지만 과적합이 커졌다")
    callout(s, 0.5, 5.75, 12.33, 1.4, "결론: 최종 모델은 E1, 남은 과제는 데이터",
            ["E3·E4에서 dance→taekwondo는 0.35 → 0.08~0.13까지 줄었다. 그러니 문제를 푸는 방향(움직임 정보)은 맞다. 하지만 학습 영상이 클래스당 4개뿐이라, 입력이나 모델이 커지면 영상마다의 특징을 외운다. "
             "그래서 테스트에서 가장 안정적인 E1을 최종으로 정했다. 다음에 할 일은 학습 데이터를 늘리는 것이다(좌우 반전 증강, 클래스당 영상 추가). 03에서 실패 원인과 함께 다룬다."], 12)


def mx_baseline_vs_final():
    s = section_slide(S_MODEL, "베이스라인 대비 최종 모델: 정확도보다 안정성이 크게 좋아졌다")
    pic = picture(s, A / "curves_E0_E1.png", 0.5, 2.15, h=2.6)
    text(s, 0.5, 2.15 + 2.65, pic.width / 914400, 0.5, "검증 정확도 곡선(파랑)과 학습 정확도(회색), 점은 선택된 epoch. E0는 4 epoch 안에 최고점을 찍고, E1은 20 epoch 이후까지 오른다.", 10, GRAY)
    picture(s, A / "confusion_E0_E1.png", 7.2, 2.15, h=2.6)
    text(s, 7.2, 4.8, 5.63, 0.4, "테스트 윈도우 혼동 행렬 (시드 3개 합, 행 기준 비율)", 10, GRAY)
    rows = [["지표 (시드 3개)", "E0 베이스라인", "E1 최종", "변화"],  # noqa
            ["테스트 윈도우 정확도", "0.734 ± 0.085", "0.765 ± 0.026", "+0.031, 편차 1/3"],
            ["테스트 영상 정확도", "0.778", "0.889", "6개 중 4.7 → 5.3"],
            ["dance→taekwondo", "0.442 ± 0.278", "0.346 ± 0.019", "편차 0.28 → 0.02"],
            ["baseball 테스트 정확도", "0.620", "0.755", "+0.135"],
            ["최종 체크포인트 (seed 1)", "—", "윈도우 0.762, 영상 6/6", "검증 0.762로 선택"]]
    table(s, 0.5, 5.35, 12.33, rows, [3.4, 2.8, 3.1, 3.03], size=11, row_h=0.32)


# ----------------------------------------------------------------------------- 03 analysis
def an_confusion():
    for sh in list(S_ANALYSIS.shapes):          # drop the template's sample-code box
        if sh.name == "Code":
            sh._element.getparent().remove(sh._element)
    s = section_slide(S_ANALYSIS, "가장 자주 헷갈린 쌍은 dance → taekwondo (dance 윈도우의 36%)")
    picture(s, A / "confusion_final.png", 0.5, 2.15, w=7.2)
    text(s, 0.5, 5.3, 7.2, 0.4, "최종 모델(E1, seed 1)의 테스트 혼동 행렬. 영상 단위로는 6개 모두 맞혔다.", 10, GRAY)
    rows = [["클래스", "테스트 윈도우", "정확도", "가장 많이 틀린 쪽"],
            ["baseball", "72", "0.750", "taekwondo 16"],
            ["dance", "132", "0.614", [("taekwondo 48", {"bold": True, "color": RED})]],
            ["taekwondo", "182", "0.874", "baseball 16"]]
    table(s, 8.0, 2.2, 4.83, rows, [1.25, 1.2, 0.95, 1.43], size=11, row_h=0.42)
    text(s, 8.0, 4.15, 4.83, 3.1, [
        [("관찰", {"bold": True, "color": BLUE})],
        "dance가 가장 약하고, 틀린 dance 윈도우는 거의 모두 taekwondo로 간다(dance→baseball은 3개).",
        "baseball↔taekwondo도 양쪽으로 16개씩 섞인다. 둘 다 한 번에 몸을 회전하며 치는 동작이다.",
        "영상 단위로는 다 맞지만 dance 영상의 확신도는 57~62%로 낮다. 틀린 윈도우가 영상 전체에 퍼져 있어서 평균하면 겨우 넘는다.",
    ], 12, space=6)


def an_timeline():
    s = section_slide(S_ANALYSIS, "언제 틀리나: 동작이 아닌 ‘순간’마다 다르게 틀린다")
    picture(s, A / "timelines_final.png", 0.5, 2.1, w=8.3)
    text(s, 0.5, 5.15, 8.3, 0.35, "테스트 영상 6개의 윈도우별 예측(색)과 틀린 윈도우(▼). 괄호는 영상별 윈도우 정확도. 빈 곳은 제외 구간이나 자세 미검출.", 10, GRAY)
    text(s, 9.05, 2.15, 3.78, 5.1, [
        [("dance (55~63%)", {"bold": True, "color": RGBColor(0x28, 0x8C, 0xEB)})],
        "틀린 구간이 한 장면에 몰리지 않고 영상 전체에 흩어져 있다. 6ki4는 24~27초, 43~50초처럼 몇 초씩 이어지기도 한다.",
        [("baseball (56~78%)", {"bold": True, "color": RGBColor(0xE0, 0x82, 0x00)})],
        "VRpI는 10~15초, 31~33초에 taekwondo로 몰려 틀린다. MkKZ는 스윙 뒤 공을 잡는 뒷모습 구간이 전부 틀렸다.",
        [("taekwondo (68~90%)", {"bold": True, "color": RGBColor(0xA0, 0x50, 0xB4)})],
        "카메라가 돌며 찍은 품새(BLlr)도 90%를 맞혔다. 몸 방향 정규화가 효과를 낸 부분이다. 틀린 곳은 주로 16~20초 구간이며 baseball로 갔다.",
    ], 12, space=5)
    callout(s, 0.5, 5.6, 8.3, 1.15, "다음 두 장에서 다시 본 틀린 클립",
            ["① dance → taekwondo: 가장 확신하며 틀린 6ki4 43.5초 윈도우 (taekwondo 확률 1.00)",
             "② baseball → taekwondo: MkKZ 3~5초 (E1의 시드 3개 중 2개에서 영상 전체가 taekwondo로 판정됨)"], 12)


def an_fail_dance():
    s = section_slide(S_ANALYSIS, "실패 ① dance → taekwondo: 절반은 데이터, 절반은 모델 쪽 원인")
    picture(s, A / "nn_test.png", 0.5, 2.15, h=3.3, border=RED)
    picture(s, A / "nn_train.png", 3.15, 2.15, h=3.3, border=RGBColor(0xA0, 0x50, 0xB4))
    text(s, 0.5, 5.5, 2.5, 0.6, [[("테스트 dance", {"bold": True, "color": RED})], "6ki4 43.5초, 예측 taekwondo 1.00"], 10, space=1)
    text(s, 3.15, 5.5, 2.5, 0.6, [[("가장 가까운 학습 윈도우", {"bold": True, "color": RGBColor(0xA0, 0x50, 0xB4)})], "FKAj 1.5초 (태극 8장 시작 전 준비 자세)"], 10, space=1)
    text(s, 0.5, 6.25, 5.2, 1.0, "방법: 정규화한 2970차원 입력 공간에서 틀린 윈도우와 유클리드 거리가 가장 가까운 학습 윈도우를 찾았다.", 10, GRAY)
    text(s, 6.0, 2.15, 6.83, 0.4, "틀린 dance 윈도우 48개의 최근접 학습 윈도우", 14, BLUE, bold=True)
    rows = [["최근접 학습 윈도우의 클래스", "비율", "뜻"],
            ["taekwondo", "42%", "입력 자체가 taekwondo 학습 데이터와 닮았다 → 데이터 쪽"],
            ["dance", "54%", "가장 닮은 것은 dance인데 taekwondo로 판정 → 모델 쪽"],
            ["baseball", "4%", "—"]]
    table(s, 6.0, 2.6, 6.83, rows, [2.3, 0.7, 3.83], size=11, row_h=0.42)
    callout(s, 6.0, 4.5, 3.3, 2.0, "데이터 쪽 원인",
            ["가장 확신한 오류의 짝이 품새 시작 전 ‘준비 자세’다. 01에서 대기 자세를 그 클래스로 넣기로 했기 때문에, 서 있거나 팔을 모은 자세가 taekwondo 쪽으로 학습됐을 가능성이 크다. 안무 중 멈춘 순간이 여기에 걸린다."], 11)
    callout(s, 9.53, 4.5, 3.3, 2.0, "모델 쪽 원인",
            ["나머지 절반은 dance와 더 닮았는데도 틀렸다. MLP는 1초를 한 줄로 펼쳐 자세를 외울 뿐 리듬을 보지 못하고, 학습 dance가 4개 영상뿐이라 결정 경계가 그 영상들에 맞춰져 있다(E3·E4에서 확인)."], 11)


def an_fail_mkkz():
    s = section_slide(S_ANALYSIS, "실패 ② baseball → taekwondo: 뒷모습·하반신 잘림·타격 뒤 동작")
    picture(s, A / "mkkz_ok.png", 0.5, 2.15, h=3.3, border=GREEN)
    picture(s, A / "mkkz_bad.png", 3.15, 2.15, h=3.3, border=RED)
    text(s, 0.5, 5.5, 2.5, 0.6, [[("1.5초: baseball 정답", {"bold": True, "color": GREEN})], "옆모습, 배트를 든 스탠스"], 10, space=1)
    text(s, 3.15, 5.5, 2.5, 0.6, [[("4.5초: taekwondo로 틀림", {"bold": True, "color": RED})], "뒷모습, 공을 잡으려 팔을 든 자세"], 10, space=1)
    text(s, 0.5, 6.25, 5.2, 1.0, "윈도우 예측: b b b b b T T T T (5초 영상, 9개). 최종 seed는 52%로 겨우 맞혔고, E1 시드 0·2는 영상 전체를 taekwondo로 판정했다.", 10, GRAY)
    rows = [["원인", "쪽", "근거"],
            ["카메라가 타자 뒤에서 찍고 무릎 아래가 잘림", "데이터", "학습 baseball은 전신이 보이는 영상으로 골랐다. 잘린 하반신은 MediaPipe가 추정한 값이다"],
            ["스윙 뒤 돌아서 공을 잡는 동작", "라벨", "‘타격 스윙과 전후 자세’ 기준에 애매하게 걸친다. 무관 장면으로 잘라냈어야 했다"],
            ["팔을 들고 몸을 돌린 자세 → 품새 막기와 비슷", "모델", "자세만 보는 MLP는 배트·공 같은 도구 정보가 없다"],
            ["영상이 짧아(9윈도우) 몇 개만 틀려도 판정이 뒤집힘", "평가", "영상 단위 정확도가 시드마다 흔들린 주원인"]]
    table(s, 6.0, 2.2, 6.83, rows, [2.55, 0.75, 3.53], size=10.5, row_h=0.62)
    callout(s, 6.0, 5.55, 6.83, 1.2, "배운 점",
            ["01에서 ‘원하는 사람을 잡았는가’만 확인했지, ‘학습과 같은 각도·범위로 찍혔는가’는 확인하지 않았다. 학습 데이터에 없는 시점(뒷모습, 상반신 클로즈업)이 가장 먼저 무너진다."], 11)


def an_demo_future():
    s = section_slide(S_ANALYSIS, "시각화와 남은 실패: 다른 사람·각도·환경에서는 어디서 틀릴까")
    picture(s, A / "demo_wrong.png", 0.5, 2.15, w=4.1)
    picture(s, A / "demo_ok.png", 0.5, 4.55, w=4.1)
    text(s, 0.5, 6.9, 4.1, 0.35, "데모 화면: 예측·확신도·클래스별 확률·타임라인. 틀린 순간은 빨간 테두리와 WRONG 표시.", 9, GRAY)
    rows = [["상황", "예상", "근거"],
            ["옆모습으로 찍은 춤, 뒷모습 타격", "틀림", "MkKZ 실패, 학습 dance는 정면 위주로 고름"],
            ["안무 중 멈춘 자세, 느린 안무", "taekwondo로 틀림", "실패 ①: 준비 자세와 가까움"],
            ["왼손 타자, 반대 발 발차기", "약해질 수 있음 (미확인)", "학습 영상의 좌우 방향을 따로 맞추지 않음"],
            ["여러 사람이 나오는 영상", "엉뚱한 사람 추적", "01: 던져 주는 사람·심판 추적"],
            ["카메라가 도는 영상", "견딤", "BLlr 90%, 방향 정규화 효과"]]
    table(s, 4.85, 2.2, 7.98, rows, [2.75, 1.85, 3.38], size=10.5, row_h=0.4)
    text(s, 4.85, 5.0, 7.98, 0.4, "시간이 더 있다면", 14, BLUE, bold=True)
    text(s, 4.85, 5.4, 7.98, 1.9, [
        [("데이터 늘리기: ", {"bold": True}), "클래스당 영상을 4개에서 10개 이상으로, 옆·뒷모습과 왼손잡이를 일부러 포함. 학습 때만 좌우 반전 증강."],
        [("라벨 다듬기: ", {"bold": True}), "준비 자세를 별도 ‘idle’ 클래스로 분리하거나 제외해서 ‘멈춘 자세 = taekwondo’ 학습을 끊는다. 타격 뒤 동작은 제외 구간에 넣는다."],
        [("모델: ", {"bold": True}), "데이터가 늘어난 뒤 E3·E4(속도, 시간 축 모델)를 dropout·조기 종료와 함께 다시 시험한다. 리듬 정보는 dance 구분에 효과가 있었다."],
    ], 11, bullet=True, space=4)


# ----------------------------------------------------------------------------- 04 reproducibility
def rp_repo():
    s = section_slide(S_REPRO, "README만 보고 p1_2 → p2 → p3 → p4 순서로 다시 실행할 수 있다")
    code(s, 0.5, 2.15, 7.4, 4.35, [
        "# 1. 설치 (Python 3.9.25)",
        "conda create -n ai_ml python=3.9 -y",
        "pip install -r requirements.txt",
        "",
        "# 2. 재실행 순서 (키포인트가 레포에 있어 p1은 선택)",
        "python scripts/p1_2_post_processing.py",
        "python scripts/p2_create_dataset.py",
        "python scripts/p3_train_mlp.py --exp E1_norm_body_s1 \\",
        "       --model mlp --norm body --seed 1",
        "python scripts/p4_predict.py --exp E1_norm_body_s1",
        "",
        "# 3. 데모 (원본 영상 필요: p1 먼저)",
        "python scripts/p4_predict.py --exp E1_norm_body_s1 --demo all",
        "",
        "# 실험 E0~E4 전체 (E2~E4용 30fps 데이터는 README 참고)",
        "python scripts/run_experiments.py --seeds 0 1 2",
    ], 11)
    text(s, 8.2, 2.15, 4.63, 0.4, "README에 넣은 네 가지", 14, BLUE, bold=True)
    for k, (t1, t2) in enumerate([("1  Python 버전과 설치", "Python 3.9 + pip install -r requirements.txt (버전 고정)"),
                                  ("2  학습 명령", "최종 모델과 E0~E4 실험 전체 재현 명령"),
                                  ("3  데모 실행 방법", "--demo all (MP4), --input (3D 뷰어)"),
                                  ("4  결과 요약", "E0~E4 표 (평균 ± 표준편차), 최종 체크포인트 성능")]):
        chip(s, 8.2, 2.6 + k * 0.92, 4.63, 0.8, t1, t2)
    callout(s, 8.2, 6.35, 4.63, 0.9, "GitHub 레포 (제출 시 Public)", ["https://github.com/star1206/final_project"], 11)


def rp_checks():
    s = section_slide(S_REPRO, "재현성을 위해 한 것: 키포인트·체크포인트 포함, 영상 제외, 시드 고정")
    code(s, 0.5, 2.15, 5.4, 4.0, [
        "final_project/",
        "├─ README.md",
        "├─ requirements.txt",
        "├─ scripts/   p1 ~ p4, common.py,",
        "│             run_experiments.py",
        "├─ data/",
        "│  ├─ sources.csv        영상 URL·제외 구간",
        "│  ├─ keypoint_index.csv  fps·검출률",
        "│  ├─ raw_keypoints/      학습·검증",
        "│  ├─ test_keypoints/     테스트",
        "│  └─ processed*/ dataset*/",
        "├─ checkpoints/   *.pth",
        "├─ results/       곡선·혼동 행렬·예측",
        "└─ docs/          데이터셋·실험 기록",
    ], 11)
    rows = [["확인한 것", "어떻게"],
            ["영상은 올리지 않는다", ".gitignore에 *.mp4, data/raw_videos/. URL은 sources.csv에 남김"],
            ["영상 없이 다시 실행", "p1_2가 키포인트와 keypoint_index.csv(fps)만으로 동작"],
            ["같은 숫자가 다시 나온다", "CPU·시드 고정. 코드 수정 후 E0·E1을 다시 돌려 소수 셋째 자리까지 같음을 확인"],
            ["테스트가 섞이지 않는다", "p2가 영상이 두 분할에 들어가면 오류를 냄"],
            ["실험 설정이 남는다", "체크포인트에 정규화·입력·데이터 폴더를 저장, p4가 그대로 읽음"],
            ["의존성 버전 고정", "numpy 1.26.4, torch 2.8.0, mediapipe 0.10.21 등"]]
    table(s, 6.2, 2.2, 6.63, rows, [2.1, 4.53], size=11, row_h=0.6)
    callout(s, 6.2, 6.5, 6.63, 0.75, "제출 직전", ["레포를 Private → Public으로 전환하고, 데모 MP4는 E-class에만 올린다."], 11, fill=NOTE)


# ----------------------------------------------------------------------------- build
cover()
ds_problem()
ds_ambiguous()
ds_acquisition()
ds_wrong_person()
ds_preprocess()
ds_split()
mx_fundamentals()
mx_story()
mx_table1()
mx_table2()
mx_baseline_vs_final()
an_confusion()
an_timeline()
an_fail_dance()
an_fail_mkkz()
an_demo_future()
rp_repo()
rp_checks()
prs.save(OUT)
print("saved", OUT, "slides", len(prs.slides))
