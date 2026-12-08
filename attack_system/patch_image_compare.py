#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
服务器侧补丁脚本：部署"图像对比 UI 改进"（无成功样本时 左原图 / 右提示）。
仅依赖标准库，无第三方包。

用法（在服务器 attack_system 目录下执行）:
    cd /home/czj/mlblack/system/attack_system-feature-kimi/attack_system
    python3 /path/to/patch_image_compare.py            # 实际打补丁（先自动备份 .bak）
    python3 /path/to/patch_image_compare.py --dry-run  # 只检查锚点，不改文件

会修改两个文件:
  1) adv_lib/engine/attack_engine_v2.py   (_build_batch_preview 无成功时也带代表性原图)
  2) web/index_app.html                    (图像对比拆成 3 分支: 有成功双图 / 无成功左原图右提示 / 兜底占位)
"""
import os
import re
import sys
import shutil

DEFAULT_BASE = os.path.dirname(os.path.abspath(__file__))
ENGINE_REL = "adv_lib/engine/attack_engine_v2.py"
HTML_REL = "web/index_app.html"

DRY = "--dry-run" in sys.argv

# 允许通过 --base 指定 attack_system 目录（把脚本放到别处也能用）
BASE = DEFAULT_BASE
for i, a in enumerate(sys.argv):
    if a == "--base" and i + 1 < len(sys.argv):
        BASE = sys.argv[i + 1]


def backup(path):
    bak = path + ".bak"
    if not os.path.exists(bak):
        shutil.copy2(path, bak)
        print(f"  [备份] {path} -> {bak}")
    else:
        print(f"  [跳过备份] 已存在 {bak}")


def read(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def write(path, text):
    if DRY:
        print(f"  [dry-run] 将写回 {path} ({len(text)} 字符)")
        return
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"  [已写回] {path}")


# ---------- 1) 引擎补丁 ----------
def patch_engine():
    print("== 引擎 adv_lib/engine/attack_engine_v2.py ==")
    path = os.path.join(BASE, ENGINE_REL)
    if not os.path.exists(path):
        print(f"  [错误] 找不到 {path}")
        return False
    text = read(path)

    # 锚点：无成功样本时的两行旧代码
    anchor_msg = 'preview["message"] = "无攻击成功的样本"'
    if anchor_msg not in text:
        print(f"  [错误] 未找到锚点 `{anchor_msg}`，可能代码已变动或已打过补丁。")
        return False

    # 已打过补丁？（存在 fallback_index 即视为已应用）
    if "fallback_index" in text:
        print("  [跳过] 引擎补丁似乎已应用（含 fallback_index）。")
        return True

    # 定位 anchor_msg 行并读取其缩进
    lines = text.splitlines(keepends=True)
    msg_idx = None
    base_indent = ""
    for i, ln in enumerate(lines):
        if anchor_msg in ln:
            msg_idx = i
            base_indent = ln[: len(ln) - len(ln.lstrip())]
            break
    if msg_idx is None:
        print("  [错误] 无法定位 anchor 行。")
        return False

    # 下一行应为 `return preview`
    if msg_idx + 1 >= len(lines) or 'return preview' not in lines[msg_idx + 1]:
        print(f"  [错误] anchor 后未紧接 `return preview`，实际: {lines[msg_idx+1] if msg_idx+1 < len(lines) else 'EOF'}")
        return False

    bi = base_indent
    new_block = (
        f'{bi}preview["message"] = "无攻击成功的样本"\n'
        f"{bi}if batch_size > 0:\n"
        f"{bi}    fallback_index = 0\n"
        f'{bi}    preview["sample_index"] = fallback_index\n'
        f'{bi}    preview["path"] = self._extract_sample_path(batch, fallback_index)\n'
        f'{bi}    preview["clean_image_base64"] = encode_image_tensor(inputs[fallback_index])\n'
        f"{bi}return preview\n"
    )
    # 替换 msg_idx 与 msg_idx+1 两行
    new_lines = lines[:msg_idx] + [new_block] + lines[msg_idx + 2 :]
    new_text = "".join(new_lines)

    if DRY:
        print("  [dry-run] 引擎补丁锚点命中，将把无成功分支改为带代表性原图。")
    else:
        backup(path)
        write(path, new_text)
    return True


# ---------- 2) HTML 补丁 ----------
def _find_matching_div_close(text, open_pos):
    """从 text 中 open_pos 处的 <div 开始，匹配到对应的 </div>，返回其结束位置。"""
    depth = 0
    # 匹配 <div ...> 与 </div>
    pattern = re.compile(r"<div\b|</div>", re.IGNORECASE)
    started = False
    for m in pattern.finditer(text, open_pos):
        tok = m.group(0).lower()
        if tok.startswith("</div"):
            depth -= 1
        else:
            depth += 1
        if not started:
            started = True
            depth = 1
            continue
        if depth == 0:
            return m.end()
    return -1


def _extract_first_img_card(block):
    """在一段 HTML 块里提取第一个 <div class="img-card"...>...</div>。"""
    start = block.find('<div')
    # 找第一个 img-card 起始
    idx = block.find('class="img-card"')
    if idx == -1:
        return None
    div_open = block.rfind("<div", 0, idx)
    if div_open == -1:
        return None
    close = _find_matching_div_close(block, div_open)
    if close == -1:
        return None
    return block[div_open:close]


def patch_html():
    print("== 前端 web/index_app.html ==")
    path = os.path.join(BASE, HTML_REL)
    if not os.path.exists(path):
        print(f"  [错误] 找不到 {path}")
        return False
    text = read(path)

    old_cond = 'v-if="currentBatchPreview && currentBatchPreview.clean_image_base64"'
    new_cond = 'v-if="currentBatchPreview && currentBatchPreview.has_success && currentBatchPreview.clean_image_base64"'

    if "has_success &&" in text:
        print("  [跳过] HTML 补丁似乎已应用（v-if 已含 has_success）。")
        return True

    pos = text.find(old_cond)
    if pos == -1:
        print(f"  [错误] 未找到图像对比锚点 `{old_cond}`，可能模板已变动。")
        return False

    # 定位该 v-if 所在 <div 的起始
    div_open = text.rfind("<div", 0, pos)
    if div_open == -1:
        print("  [错误] 找不到 v-if 所在 <div 起始。")
        return False

    div_close = _find_matching_div_close(text, div_open)
    if div_close == -1:
        print("  [错误] 无法匹配 v-if 块的 </div>。")
        return False

    # 提取原双图块里的第一个 img-card（原图卡片）用于复用样式
    block = text[div_open:div_close]
    left_card = _extract_first_img_card(block)
    if left_card is None:
        print("  [警告] 未提取到原 img-card，将使用通用占位左卡。")
        left_card = (
            '<div class="img-card">\n'
            '  <div class="img-title">{{ t(\'originalImage\') }}</div>\n'
            '  <img :src="\'data:image/png;base64,\' + currentBatchPreview.clean_image_base64" class="preview-img" />\n'
            "</div>"
        )

    new_branch = (
        '\n<div v-else-if="currentBatchPreview && currentBatchPreview.clean_image_base64" class="img-grid">\n'
        f"{left_card}\n"
        '  <div class="img-card" style="display:flex;align-items:center;justify-content:center;'
        "background:#f3f4f6;color:#6b7280;border:1px dashed #d1d5db;border-radius:8px;min-height:180px;\">\n"
        "    {{ translatePreviewMessage(currentBatchPreview.message || t(\"noSuccessfulSample\")) }}\n"
        "  </div>\n"
        "</div>\n"
    )

    # 关键: 先在【原始 text】的 div_close 处插入分支（div_close 基于原始长度计算，不能先改 v-if 再插）
    text_inserted = text[:div_close] + new_branch + text[div_close:]
    # 再仅把第一个真实 v-if 改为含 has_success（count=1，避免误改刚插入的 v-else-if 中的子串）
    text_final = text_inserted.replace(old_cond, new_cond, 1)

    if DRY:
        print("  [dry-run] HTML 锚点命中，将插入 v-else-if 分支（左原图 / 右提示）。")
    else:
        backup(path)
        write(path, text_final)
    return True


if __name__ == "__main__":
    print(f"BASE={BASE}")
    print(f"模式={'DRY-RUN' if DRY else '实际修改（含备份）'}\n")
    if not os.path.isdir(BASE):
        print(f"[错误] BASE 目录不存在: {BASE}")
        sys.exit(1)
    ok1 = patch_engine()
    print()
    ok2 = patch_html()
    print()
    if ok1 and ok2:
        print("全部完成。若已实际修改，请重启 uvicorn 并浏览器硬刷新(Ctrl+Shift+R)验证。")
    else:
        print("存在错误，请根据上述提示调整或把相关片段发我。")
        sys.exit(1)
