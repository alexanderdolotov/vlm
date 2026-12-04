import re
from xml.dom.minidom import parseString

from make_charts import LEFT, RIGHT, THEMES, WIDTH, bar_chart


def test_each_row_gets_a_bar_as_long_as_its_score():
    rows = [("a & b", "local", True, 1.0, 0.9, 1.0), ("c", "cloud", False, 0.5, 0.4, 0.6)]
    svg = bar_chart("Title", rows, ["note"], "light")
    bars = [p for p in parseString(svg).getElementsByTagName("path") if p.getAttribute("class") == "bar"]
    assert [bar.getAttribute("fill") for bar in bars] == [THEMES["light"]["trained"], THEMES["light"]["other"]]
    plot = WIDTH - LEFT - RIGHT
    ends = [float(re.search(r" Q([\d.]+),", bar.getAttribute("d")).group(1)) for bar in bars]
    assert ends == [LEFT + plot, LEFT + 0.5 * plot]
