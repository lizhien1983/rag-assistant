"""生成演示用 PDF（文字版，含页码事实点），用于跑通与验收演示。

也可以直接换成客户自己的 2–3 份脱敏文档。
"""
from __future__ import annotations

import glob
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

OUT = Path(__file__).resolve().parent / "data" / "documents"
MIRROR = Path(__file__).resolve().parent / "samples" / "documents"
OUT.mkdir(parents=True, exist_ok=True)
MIRROR.mkdir(parents=True, exist_ok=True)

FONT_CANDIDATES = [
    # Linux
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/arphic/uming.ttc",
    "/home/user/.fonts/simhei-sc.otf",
    # Windows
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\simhei.ttf",
    r"C:\Windows\Fonts\simsun.ttc",
    # macOS
    "/System/Library/Fonts/PingFang.ttc",
    "/Library/Fonts/Arial Unicode.ttf",
]

FONT = "Helvetica"


def _register_cjk() -> str | None:
    """找一个能写中文的字体。找不到就退回 reportlab 自带的 CID 字体（无需字体文件）。"""
    for path in FONT_CANDIDATES:
        if not Path(path).exists():
            continue
        try:
            kwargs = {"subfontIndex": 0} if path.lower().endswith((".ttc", ".otf")) else {}
            pdfmetrics.registerFont(TTFont("CJK", path, **kwargs))
            return "CJK"
        except Exception:
            continue
    for path in glob.glob("/usr/share/fonts/**/*.ttf", recursive=True) + glob.glob(
        r"C:\Windows\Fonts\*.ttf"
    ):
        try:
            pdfmetrics.registerFont(TTFont("CJK", path))
            return "CJK"
        except Exception:
            continue
    try:
        from reportlab.pdfbase.cidfonts import UnicodeCIDFont

        pdfmetrics.registerFont(UnicodeCIDFont("STSong-Light"))
        return "STSong-Light"
    except Exception:
        return None


FONT_CJK = _register_cjk()


def _has_cjk(text: str) -> bool:
    return any("\u4e00" <= ch <= "\u9fff" for ch in text)


def write_pdf(filename: str, pages: list[str]) -> Path:
    path = OUT / filename
    c = canvas.Canvas(str(path), pagesize=A4)
    width, height = A4
    for page_no, body in enumerate(pages, start=1):
        # 含中文的页必须用 CJK 字体，否则字会变成 ■，抽文字时也拿不到字
        font = FONT_CJK if (_has_cjk(body) and FONT_CJK) else FONT
        c.setFont(font, 11)
        y = height - 60
        for line in body.split("\n"):
            if y < 60:
                break
            c.drawString(56, y, line[:90])
            y -= 18
        c.setFont(font, 8)
        c.drawRightString(width - 56, 36, f"- {page_no} -")
        c.showPage()
    c.save()
    (MIRROR / filename).write_bytes(path.read_bytes())
    return path


MANUAL = [
    """Aurora X200 Portable Scanner
Product Manual, Rev. C

1. Overview
The Aurora X200 is a handheld document scanner for field engineers.
It captures A4 pages at 300 dpi and streams them over Wi-Fi 6.

Box contents:
  - Aurora X200 scanner unit
  - USB-C charging cable
  - Quick start card
  - Protective travel case""",
    """2. Technical Specifications

Dimensions            268 x 52 x 41 mm
Weight                412 g (including battery)
Battery life          up to 18 hours of continuous scanning
Charging time         2.5 hours via USB-C PD 30 W
Connectivity          Wi-Fi 6 (2.4 / 5 GHz), USB-C, Bluetooth 5.2
Ingress protection    IP54 (dust and splash resistant)
Operating temp.       0 C to 40 C
Storage               internal 32 GB, no SD card slot""",
    """3. Maintenance

Daily      Wipe the scan window with a dry microfibre cloth.
Weekly     Run the built-in calibration routine from the settings menu.
Air filter Replace the air filter every 500 operating hours or every 6 months,
           whichever comes first. Part number: AF-X200-01.
Battery    The battery is not user replaceable. Contact service after 800 cycles.

Note: never use alcohol-based cleaners on the scan window; it will haze the coating.""",
    """4. Troubleshooting

E-101  Battery below 5 percent. Charge for at least 30 minutes.
E-204  Optical module out of alignment. Power off, reseat the ribbon cable,
       then run calibration.
E-307  Wi-Fi handshake failed. Forget the network and pair again.
E-512  Internal storage full. Transfer images and delete local copies.

If the error persists after two restarts, open a service ticket and attach the
diagnostic log exported from Settings > Support.""",
]

BULLETIN = [
    """Field Service Bulletin FSB-2024-07
Issued 2024-07-18, applies to Aurora X200 units shipped before 2024-06-01

Subject: spurious E-204 errors during cold start

Symptom
Units report E-204 within 10 seconds of powering on when ambient temperature is
below 5 C, even though the optical module is correctly aligned.

Root cause
Firmware 3.1.x runs the alignment self-test before the sensor reaches operating
temperature.""",
    """Resolution

1. Upgrade to firmware 3.4.2 or later (Settings > About > Update).
2. If the unit still reports E-204 after the upgrade, replace the ribbon cable
   kit RC-X200-02.
3. Record the serial number in the service ticket; affected batches are tracked
   for a free cable kit until 2025-12-31.

Do not replace the optical module for this symptom. Module replacement is only
authorised after the cable kit has been tried and the error persists.""",
]

WARRANTY = [
    """Aurora X200 Limited Warranty Terms

Coverage period
The scanner is covered for 24 months from the delivery date stated on the
invoice.

What is covered
Manufacturing defects in materials and workmanship, including the optical
module, mainboard and battery.

What is not covered
  - Water damage beyond IP54 conditions
  - Cracked scan windows
  - Damage from unauthorised repair or modification
  - Consumables such as air filters and ribbon cable kits

Claim process
Open a ticket at support.example.com within 30 days of the fault appearing.
A proof of purchase is required. Turnaround time is 10 business days.""",
]

CN_DOC = [
    """Aurora X200 快速使用说明（中文）

一、产品用途
Aurora X200 是一款面向现场工程师的手持文档扫描仪，支持 A4 幅面 300 dpi 拍摄，
通过 Wi-Fi 6 实时回传。

二、保修政策
整机保修期为 24 个月，自发票注明的交付日期起算。
保修范围覆盖光学模组、主板与电池的制造缺陷。
滤芯、排线套件等易耗件不在保修范围内。

三、日常保养
每天用干燥超细纤维布擦拭扇描窗口。
每 500 个工作小时或每 6 个月更换一次空气滤芯，以先到者为准。""",
]


if __name__ == "__main__":
    files = [
        write_pdf("Aurora-X200-Product-Manual.pdf", MANUAL),
        write_pdf("Field-Service-Bulletin-FSB-2024-07.pdf", BULLETIN),
        write_pdf("Aurora-X200-Warranty-Terms.pdf", WARRANTY),
        write_pdf("Aurora-X200-Quick-Guide-zh.pdf", CN_DOC),
    ]
    print(f"字体：拉丁 {FONT} / 中文 {FONT_CJK}")
    for f in files:
        print(f"{f.name}  {f.stat().st_size/1024:.1f} KB")
