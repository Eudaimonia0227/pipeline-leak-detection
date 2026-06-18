from copy import deepcopy
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from lxml import etree


DOC_PATH = Path(r"C:\Users\31613\Desktop\Graduation_Project\2207010118-范万凯-基于多源数据融合的输油管线泄漏检测算法.docx")
OUTPUT_PATH = DOC_PATH.with_name(DOC_PATH.stem + "-5.3修正-5.4新增表格-完整保留.docx")

NS = {
    "w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
}
W = NS["w"]
XML_SPACE = "{http://www.w3.org/XML/1998/namespace}space"


def w(tag):
    return f"{{{W}}}{tag}"


def paragraph_text(paragraph):
    return "".join(node.text or "" for node in paragraph.xpath(".//w:t", namespaces=NS))


def set_text_container(parent, text):
    for child in list(parent):
        if child.tag not in {w("pPr"), w("tcPr")}:
            parent.remove(child)

    if parent.tag == w("tc"):
        paragraph = etree.SubElement(parent, w("p"))
    else:
        paragraph = parent

    run = etree.SubElement(paragraph, w("r"))
    text_node = etree.SubElement(run, w("t"))
    text_node.set(XML_SPACE, "preserve")
    text_node.text = text


def set_paragraph_text(paragraph, text):
    set_text_container(paragraph, text)


def set_cell_text(cell, text):
    set_text_container(cell, text)


def make_paragraph(text):
    paragraph = etree.Element(w("p"))
    set_paragraph_text(paragraph, text)
    return paragraph


def make_table(rows):
    table = etree.Element(w("tbl"))

    table_pr = etree.SubElement(table, w("tblPr"))
    table_w = etree.SubElement(table_pr, w("tblW"))
    table_w.set(w("w"), "0")
    table_w.set(w("type"), "auto")

    borders = etree.SubElement(table_pr, w("tblBorders"))
    for name in ["top", "left", "bottom", "right", "insideH", "insideV"]:
        border = etree.SubElement(borders, w(name))
        border.set(w("val"), "single")
        border.set(w("sz"), "4")
        border.set(w("space"), "0")
        border.set(w("color"), "auto")

    grid = etree.SubElement(table, w("tblGrid"))
    for _ in rows[0]:
        col = etree.SubElement(grid, w("gridCol"))
        col.set(w("w"), "1700")

    for row_values in rows:
        tr = etree.SubElement(table, w("tr"))
        for value in row_values:
            tc = etree.SubElement(tr, w("tc"))
            tc_pr = etree.SubElement(tc, w("tcPr"))
            tc_w = etree.SubElement(tc_pr, w("tcW"))
            tc_w.set(w("w"), "1700")
            tc_w.set(w("type"), "dxa")
            set_cell_text(tc, value)

    return table


def ensure_table_columns(table, desired_count):
    grid = table.find("./w:tblGrid", namespaces=NS)
    if grid is not None:
        cols = grid.findall("./w:gridCol", namespaces=NS)
        while len(cols) < desired_count:
            new_col = deepcopy(cols[-1]) if cols else etree.Element(w("gridCol"))
            if not cols:
                new_col.set(w("w"), "1200")
            grid.append(new_col)
            cols.append(new_col)

    for row in table.findall("./w:tr", namespaces=NS):
        cells = row.findall("./w:tc", namespaces=NS)
        while len(cells) < desired_count:
            new_cell = deepcopy(cells[-1]) if cells else etree.Element(w("tc"))
            set_cell_text(new_cell, "")
            row.append(new_cell)
            cells.append(new_cell)


def fill_table(table, rows):
    ensure_table_columns(table, len(rows[0]))
    table_rows = table.findall("./w:tr", namespaces=NS)
    for r_idx, row_values in enumerate(rows):
        row = table_rows[r_idx]
        cells = row.findall("./w:tc", namespaces=NS)
        for c_idx, value in enumerate(row_values):
            set_cell_text(cells[c_idx], value)


def insert_section_5_4_table(root):
    body = root.find(".//w:body", namespaces=NS)
    if body is None:
        return

    lead = (
        "为更直观地比较不同检测模型的结果，本文进一步整理智能模型、压力机理模型、流量机理模型以及 "
        "D-S 融合模型在测试数据上的主要指标，如表5-4所示。"
    )
    caption = "表5-4 智能模型、机理模型与融合模型检测结果对比"
    table = make_table(
        [
            ["模型", "ACC", "Precision", "Recall", "F1"],
            ["智能模型（MAFE）", "0.8989", "0.7097", "0.7021", "0.7059"],
            ["压力 STA/LTA", "0.8964", "0.7378", "0.6164", "0.6717"],
            ["流量 STA/LTA", "0.8995", "0.7252", "0.6722", "0.6977"],
            ["D-S 融合模型", "0.9191", "0.8205", "0.6809", "0.7442"],
        ]
    )

    children = list(body)
    for idx, child in enumerate(children):
        if child.tag == w("p") and paragraph_text(child).startswith("本文在融合阶段引入压力机理模型"):
            body.insert(idx + 1, make_paragraph(lead))
            body.insert(idx + 2, make_paragraph(caption))
            body.insert(idx + 3, table)
            return


def update_document_xml(xml_bytes):
    root = etree.fromstring(xml_bytes)

    replacements = {
        "智能检测模型采用基于 MFCANN 改进得到的 MAFE 结构": (
            "智能检测模型采用基于 MFCANN 改进得到的 MAFE 结构，并结合自监督对比学习思想完成特征表示学习；"
            "模型训练完成后，在测试集上进行推理，得到每个窗口属于正常类或泄漏类的预测概率。根据实验结果，"
            "智能模型在测试集上的准确率为0.8989，宏平均精准率、宏平均召回率和宏平均 F1 值分别为0.8238、"
            "0.8211和0.8224；这一结果说明，模型能够从压力和流量多通道窗口数据中学习到相对稳定的判别特征。"
        ),
        "从泄漏类二分类指标来看": (
            "从泄漏类二分类指标来看，测试集共包含1088个窗口，其中正常窗口为900个，泄漏窗口为188个；"
            "智能模型正确识别正常窗口846个，误报54个，同时正确识别泄漏窗口132个，漏检56个。"
            "泄漏类精准率为0.7097，召回率为0.7021，F1 值为0.7059；与正常类相比，泄漏类样本数量较少，"
            "模型对泄漏窗口的识别难度更高，这也说明在只依赖智能模型进行判断时，仍然会存在一定的漏检风险。"
            "相关实验结果如表5-2、图5-2、图5-3所示。"
        ),
        "实验结果如表5-3所示": (
            "实验结果如表5-3所示，LSTM 模型的准确率和宏平均 F1 值分别为0.7914和0.7049，"
            "泄漏类 F1 值为0.5451；这一结果说明，传统循环神经网络虽然能够对时序依赖关系进行建模，"
            "但在提取压力、流量多通道信号之间复杂耦合特征时能力仍然有限。Transformer 模型的准确率和"
            "宏平均 F1 值分别提升到0.8686和0.8007，泄漏类召回率达到0.8245，说明自注意力机制有助于捕捉"
            "较长时间范围内的时序关联，不过该模型泄漏类精准率只有0.5849，误报情况相对较多。原始 MFCANN "
            "模型的准确率和宏平均 F1 值分别为0.8906和0.8195，泄漏类 F1 值为0.7062，整体表现明显好于 "
            "LSTM 和 Transformer，这说明多尺度卷积与注意力机制更适合用于管道压力、流量多通道时序信号的特征提取。"
        ),
        "从对比结果来看": (
            "从对比结果来看，本文采用的 MAFE 模型相较于 LSTM 和 Transformer 具有更好的综合检测表现，"
            "说明该模型在多通道泄漏检测任务中能够提取到更有效的判别特征。与原始 MFCANN 相比，MAFE 的准确率"
            "由0.8906提升到0.8989，宏平均 F1 值由0.8195提升到0.8224，说明改进结构在总体分类性能上具有一定优势。"
            "同时，MAFE 的泄漏类精准率达到0.7097，高于原始 MFCANN 的0.6590，说明 MAFE 在判断泄漏窗口时可靠性更高，"
            "能够在一定程度上减少误报。虽然 MFCANN 的泄漏类召回率更高，且泄漏类 F1 值与 MAFE 基本持平，但对应的误报"
            "数量也有所增加；相比之下，MAFE 在准确率、宏平均 F1 以及泄漏类精准率方面表现更优，更适合作为后续证据融合中"
            "智能模型概率的来源。"
        ),
        "当前实验中，MAFE 的性能优势还没有完全体现出来": (
            "当前实验中，MAFE 的优势主要体现在总体准确率、宏平均 F1 以及泄漏类精准率方面，而在泄漏召回率上的优势还没有"
            "完全体现出来，这主要与数据规模、泄漏样本数量以及泄漏场景多样性有限有关；测试集中泄漏窗口数量明显少于正常窗口，"
            "且数据来源和泄漏模式相对集中，使原始 MFCANN 已经能够较好拟合当前数据分布，在这种情况下，改进结构在泛化能力和"
            "复杂特征表达方面的优势比较难充分发挥。随着后续数据规模扩大、工况类型增加，以及噪声水平和泄漏模式变得更加复杂，"
            "MAFE 对多通道复杂特征的建模能力有望得到更充分体现。本文保留 MAFE 作为智能检测模型，一方面是因为它在当前实验中"
            "已经取得了优于 LSTM、Transformer 且与强基线 MFCANN 相近甚至略优的综合检测性能，另一方面也是因为它的结构设计更贴合"
            "管道泄漏检测任务的实际需求，并且能够为后续与机理模型、D-S 证据融合方法结合提供更具扩展性的智能模型基础。"
        ),
    }

    for paragraph in root.xpath(".//w:p", namespaces=NS):
        text = paragraph_text(paragraph)
        for prefix, replacement in replacements.items():
            if text.startswith(prefix):
                set_paragraph_text(paragraph, replacement)
                break

    tables = root.xpath(".//w:tbl", namespaces=NS)

    fill_table(
        tables[3],
        [
            ["类型", "ACC", "Precision", "Recall", "F1"],
            ["总体（宏平均）", "0.8989", "0.8238", "0.8211", "0.8224"],
            ["泄漏类", "-", "0.7097", "0.7021", "0.7059"],
        ],
    )

    fill_table(
        tables[4],
        [
            ["模型", "ACC", "Macro Precision", "Macro Recall", "Macro F1", "泄漏类 Precision", "泄漏类 Recall", "泄漏类 F1"],
            ["LSTM", "0.7914", "0.6852", "0.7645", "0.7049", "0.4373", "0.7234", "0.5451"],
            ["Transformer", "0.8686", "0.7724", "0.8511", "0.8007", "0.5849", "0.8245", "0.6843"],
            ["MFCANN", "0.8906", "0.8037", "0.8392", "0.8195", "0.6590", "0.7606", "0.7062"],
            ["MAFE", "0.8989", "0.8238", "0.8211", "0.8224", "0.7097", "0.7021", "0.7059"],
        ],
    )

    insert_section_5_4_table(root)

    return etree.tostring(root, xml_declaration=True, encoding="UTF-8", standalone="yes")


def main():
    if not DOC_PATH.exists():
        raise FileNotFoundError(DOC_PATH)

    with ZipFile(DOC_PATH, "r") as zin, ZipFile(OUTPUT_PATH, "w", ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "word/document.xml":
                data = update_document_xml(data)
            zout.writestr(item, data)

    print(f"updated: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
