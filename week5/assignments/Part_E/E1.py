from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

HERE=Path(__file__).resolve().parents[1]
OUT=HERE/"outputs"/"Part_E"
OUT.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(HERE))
import vizlib

vizlib.style_defaults()
text=[
("Channel budget",
 "GDP per capita uses horizontal position on a log scale because multiplicative differences must be read in proportion. "
 "Healthcare access uses vertical position because it is the 0-100 outcome requiring the most precise comparison. "
 "Population uses bubble area, not radius, so its effect is square-root transformed for display. "
 "Region uses hue plus distinct shapes: identity, not amount. GDP is placed by position before population area."),
("Parallel coordinates",
 "I used min-max scaling so all axes share 0-1 limits and the selected relationships are easy to compare. "
 "The axis order was computed with the absolute-correlation greedy chain, yielding healthcare_access -> cases_per_100k -> urban_pct -> median_age -> gdp_pc. "
 "The adjacent access/case pair is the strongest negative relationship (r=-0.799). "
 "It also exposes the simultaneous transitions across multiple variables that a pairwise scatter matrix would show as separate panels rather than one continuous profile."),
("Spatial decisions",
 "I mapped cases per 100,000 residents, not case counts, because district populations differ and the task is outbreak risk. "
 "Five natural (Jenks) classes were used to minimize within-class variance and name the exact breaks. "
 "Boundaries were projected with Lambert cylindrical equal-area before area-based colouring, sharing one reference latitude across all districts."),
("Counterfactual",
 "A raw-count map would have named the largest-population districts D17, D13 and D09, even though the strongest rates are D19, D20 and D21. "
 "It would direct attention and resources toward densely populated places merely because more residents can generate more reports. "
 "That reputation can harm residents and can misallocate police or health resources; the normalized map and count bar were kept side by side."),
]

with PdfPages(OUT/"partE_justification.pdf") as pdf:
    fig=plt.figure(figsize=(11.7,8.3))
    fig.suptitle("Week 5 — written justification",fontsize=15,fontweight="bold",x=.06,ha="left")
    y=.86
    for heading,body in text:
        fig.text(.06,y,heading,fontsize=11,fontweight="bold")
        fig.text(.06,y-.055,body,fontsize=9,wrap=True,va="top",
                 bbox=dict(boxstyle="round,pad=.5",facecolor="#F7F9FB",edgecolor="#DFE6EE"))
        y-=.19
    fig.text(.06,.07,"Ethics note: no units were suppressed or merged. "
             "If a small unit were suppressed, the rule and count would be printed with the figure.",
             fontsize=8,color="#5B6573")
    pdf.savefig(fig,bbox_inches="tight")
    plt.close(fig)
print("Part E justification PDF created.")
