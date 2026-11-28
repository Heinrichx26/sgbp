"""Build the two editable diagrams.net sources used in the manuscript."""

from pathlib import Path
from xml.etree.ElementTree import Element, ElementTree, SubElement, indent


OUTPUT = Path(__file__).resolve().parent / "diagrams"
INK = "#24364B"
BLUE = "#315C8C"
TEAL = "#24675D"


class Diagram:
    def __init__(self, title, width, height):
        self.file = Element("mxfile", {"host": "app.diagrams.net"})
        page = SubElement(self.file, "diagram", {"name": title, "id": "main"})
        model = SubElement(page, "mxGraphModel", {
            "grid": "1", "gridSize": "10", "guides": "1", "page": "1",
            "pageScale": "1", "pageWidth": str(width), "pageHeight": str(height),
        })
        self.root = SubElement(model, "root")
        SubElement(self.root, "mxCell", {"id": "0"})
        SubElement(self.root, "mxCell", {"id": "1", "parent": "0"})
        self.edges = 0

    def vertex(self, name, label, left, top, width, height, style):
        cell = SubElement(self.root, "mxCell", {
            "id": name, "value": label, "vertex": "1", "parent": "1", "style": style,
        })
        SubElement(cell, "mxGeometry", {
            "x": str(left), "y": str(top), "width": str(width), "height": str(height),
            "as": "geometry",
        })

    def box(self, name, label, left, top, width, height, color=INK, fill="#FFFFFF", size=15):
        self.vertex(name, label, left, top, width, height,
                    f"rounded=1;arcSize=10;html=0;align=center;verticalAlign=middle;"
                    f"fontFamily=Arial;fontSize={size};fontColor={INK};strokeColor={color};"
                    f"strokeWidth=1.6;fillColor={fill};spacing=4;")

    def label(self, name, label, left, top, width, height, color=INK, align="center"):
        self.vertex(name, label, left, top, width, height,
                    f"text;html=0;align={align};fontFamily=Arial;"
                    f"fontSize=16;fontStyle=1;fontColor={color};strokeColor=none;fillColor=none;")

    def panel(self, name, left, top, width, height, color):
        self.vertex(name, "", left, top, width, height,
                    f"rounded=1;arcSize=4;dashed=1;dashPattern=5 4;strokeColor={color};"
                    "strokeWidth=1.3;fillColor=none;")

    def edge(self, source, target, start, end, points=()):
        self.edges += 1
        style = (f"endArrow=block;endFill=1;endSize=7;strokeWidth=1.6;strokeColor={INK};"
                 f"exitX={start[0]};exitY={start[1]};entryX={end[0]};entryY={end[1]};")
        cell = SubElement(self.root, "mxCell", {
            "id": f"arrow-{self.edges}", "edge": "1", "parent": "1",
            "source": source, "target": target, "style": style,
        })
        geometry = SubElement(cell, "mxGeometry", {"relative": "1", "as": "geometry"})
        if points:
            waypoints = SubElement(geometry, "Array", {"as": "points"})
            for left, top in points:
                SubElement(waypoints, "mxPoint", {"x": str(left), "y": str(top)})

    def save(self, name):
        indent(self.file, space="  ")
        ElementTree(self.file).write(OUTPUT / f"{name}.drawio", encoding="utf-8", xml_declaration=True)


def roadmap():
    drawing = Diagram("Study roadmap", 790, 346)
    columns = (
        ("Workload", INK, ("Input-state ensemble", "Detuning realizations\nand time bins", "Repeated statewise\npropagation")),
        ("Propagation", BLUE, ("Affine Liouvillian\nassembly", "Block exponential\naction", "Krylov action with\nrecycling and guard")),
        ("Assessment", TEAL, ("Local error and\nstructure diagnostics", "Runtime and memory\nacross workloads", "Score agreement and\nwaveform ranking")),
    )
    for column, (title, color, boxes) in enumerate(columns):
        left = 15 + 260 * column
        drawing.label(f"h{column}", title, left, 8, 240, 28, color)
        for row, label in enumerate(boxes):
            drawing.box(f"c{column}r{row}", label, left, 44 + 76 * row, 240, 56, color)
    for row in range(3):
        for column in range(2):
            drawing.edge(f"c{column}r{row}", f"c{column + 1}r{row}", (1, 0.5), (0, 0.5))
    for column in range(3):
        for row in range(2):
            drawing.edge(f"c{column}r{row}", f"c{column}r{row + 1}", (0.5, 1), (0.5, 0))
    drawing.box("out", "Ensemble evaluation of candidate gate waveforms", 144, 277, 502, 44, TEAL, "#F2F8F5")
    drawing.edge("c1r2", "out", (0.5, 1), (0.5, 0))
    drawing.save("research_roadmap")


def workflow():
    """Generator chain on the upper row, state chain on the lower row.

    Labels carry LaTeX math; the Inkscape PDF_TEX export lets LaTeX typeset them.
    """
    drawing = Diagram("Block propagation workflow", 940, 318)
    drawing.panel("realizations", 230, 10, 470, 298, INK)
    drawing.panel("bins", 430, 45, 255, 253, TEAL)
    drawing.label("rtitle", r"Realization $s$", 243, 15, 150, 24, INK, "left")
    drawing.label("btitle", r"Time bin $j$", 442, 50, 150, 24, TEAL, "left")
    big = dict(size=22)
    drawing.box("fixed", "Fixed operators\n" r"$\mathcal{L}_{\mathrm{diss}},\ \mathcal{L}_{0},\ \mathcal{L}_{n_1},\ \mathcal{L}_{n_2}$"
                "\n" r"$\mathcal{L}_{\mathrm{re}},\ \mathcal{L}_{\mathrm{im}}$", 10, 66, 205, 98, BLUE, "#F3F7FC", **big)
    drawing.box("inputs", "Input block\n" r"$V_0\in\mathbb{C}^{d_L\times m}$", 10, 201, 205, 70, BLUE, "#F3F7FC", **big)
    drawing.box("sample", r"Sample $\eta_{1,s},\eta_{2,s}$" "\n" r"form $\mathcal{L}_{\mathrm{base}}^{(s)}$",
                245, 80, 170, 70, BLUE, **big)
    drawing.box("update", r"Update $\mathcal{L}_{j}^{(s)}$" "\n" r"with $\Omega_{\mathrm{re},j},\ \Omega_{\mathrm{im},j}$",
                447, 80, 210, 70, TEAL, **big)
    drawing.box("propagate", r"$V_{j+1}^{(s)}=e^{\Delta t\,\mathcal{L}_{j}^{(s)}}V_{j}^{(s)}$" "\n" "block exponential\nor Krylov action",
                447, 186, 210, 100, TEAL, **big)
    drawing.box("average", "Average blocks\n" r"$\bar V_N=\frac{1}{S}\sum_{s}V_N^{(s)}$", 722, 210, 210, 70, TEAL, "#F2F8F5", **big)
    drawing.box("score", "Fidelity, leakage,\nand waveform score", 722, 80, 210, 70, TEAL, "#F2F8F5", **big)
    drawing.edge("fixed", "sample", (1, 0.5), (0, 0.5))
    drawing.edge("sample", "update", (1, 0.5), (0, 0.5))
    drawing.edge("update", "propagate", (0.5, 1), (0.5, 0))
    drawing.edge("inputs", "propagate", (1, 0.5), (0, 0.5))
    drawing.edge("propagate", "update", (1, 0.22), (1, 0.5), ((672, 208), (672, 115)))
    drawing.edge("propagate", "average", (1, 0.59), (0, 0.5))
    drawing.edge("average", "score", (0.5, 0), (0.5, 1))
    drawing.save("batched_workflow")


if __name__ == "__main__":
    OUTPUT.mkdir(exist_ok=True)
    roadmap()
    workflow()
