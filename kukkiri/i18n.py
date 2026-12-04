from __future__ import annotations

LANGUAGES = {"en": "English", "ko": "한국어", "zh_CN": "简体中文", "zh_TW": "繁體中文"}

_STRINGS = {
    "Ctrl+wheel: change brush diameter by 5 px per step. Tab / Shift+Tab on the canvas: next / previous visible object.": (
        "Ctrl+휠: 브러시 지름을 5px씩 변경. 캔버스에서 Tab / Shift+Tab: 다음 / 이전의 보이는 물체.",
        "Ctrl+滚轮：每格调整画笔直径 5 px。在画布上按 Tab / Shift+Tab：切换下一个 / 上一个可见对象。",
        "Ctrl+滾輪：每格調整畫筆直徑 5 px。在畫布上按 Tab / Shift+Tab：切換下一個 / 上一個可見物件。"),
    "Start key here": ("여기서 첫 키 설정", "在此设置起始关键帧", "在此設定起始關鍵影格"),
    "Capture this frame's visible mask as the first key. Then seek to another frame and press K. Existing detections stay unchanged outside the animation span.": (
        "현재 보이는 마스크를 첫 키로 저장합니다. 다른 프레임으로 이동해 K를 누르세요. 애니메이션 구간 밖의 기존 탐지는 유지됩니다.",
        "将当前帧可见的蒙版设为第一个关键帧，再跳到另一帧按 K。动画区间以外的原有检测保持不变。",
        "將目前影格可見的遮罩設為第一個關鍵影格，再跳到另一影格按 K。動畫區間以外的原有偵測保持不變。"),
    "Choose a motion key": ("모션 키 선택", "选择运动关键帧", "選擇移動關鍵影格"),
    "Previous motion key": ("이전 모션 키", "上一个运动关键帧", "上一個移動關鍵影格"),
    "Next motion key": ("다음 모션 키", "下一个运动关键帧", "下一個移動關鍵影格"),
    "Position, size and silhouette interpolate between neighboring keys. Paint, erase, move or resize on a generated frame to add an intermediate key; both neighboring spans update. Inspect complex shape changes and add more keys where needed.": (
        "인접 키 사이에서 위치, 크기, 윤곽을 보간합니다. 생성 프레임을 칠하거나 지우거나 이동/크기 조절하면 중간 키가 추가되고 양쪽 구간이 갱신됩니다. 복잡한 모양 변화는 확인하고 필요한 키를 추가하세요.",
        "相邻关键帧之间会插值位置、大小和轮廓。在生成帧上绘制、擦除、移动或缩放会新增中间关键帧，并更新两侧区间。复杂形变请检查并按需补充关键帧。",
        "相鄰關鍵影格之間會插值位置、大小與輪廓。在產生的影格上繪製、擦除、移動或縮放會新增中間關鍵影格，並更新兩側區間。複雜形變請檢查並依需要補充關鍵影格。"),
    "First motion key for {name}: frame {frame}. Seek to another frame and press K to add the next key.": (
        "{name} 첫 모션 키: {frame} 프레임. 다른 프레임으로 이동해 K로 다음 키를 추가하세요.",
        "{name} 的第一个运动关键帧：第 {frame} 帧。跳到另一帧按 K 添加下一个关键帧。",
        "{name} 的第一個移動關鍵影格：第 {frame} 影格。跳到另一影格按 K 新增下一個關鍵影格。"),
    "Motion key saved for {name}. Start {start}, end {end}; {count} keys.": (
        "{name} 모션 키 저장. 시작 {start}, 끝 {end}; 키 {count}개.",
        "已保存 {name} 的运动关键帧。起始 {start}，结束 {end}；共 {count} 个关键帧。",
        "已儲存 {name} 的移動關鍵影格。起始 {start}，結束 {end}；共 {count} 個關鍵影格。"),
    "Start key": ("시작 키", "起始关键帧", "起始關鍵影格"),
    "End key": ("종료 키", "结束关键帧", "結束關鍵影格"),
    "Intermediate key": ("중간 키", "中间关键帧", "中間關鍵影格"),
    "{kind}: frame {frame} ({time:.3f}s)": ("{kind}: {frame} 프레임 ({time:.3f}초)", "{kind}：第 {frame} 帧（{time:.3f} 秒）", "{kind}：第 {frame} 影格（{time:.3f} 秒）"),
    "Select a mask, then Start key here or K.": ("마스크를 선택하고 첫 키 설정 또는 K를 누르세요.", "选择蒙版，然后点击“在此设置起始关键帧”或按 K。", "選擇遮罩，然後點擊「在此設定起始關鍵影格」或按 K。"),
    "{name}: start {start} → end {end} · {count} keys": ("{name}: 시작 {start} → 끝 {end} · 키 {count}개", "{name}：起始 {start} → 结束 {end} · {count} 个关键帧", "{name}：起始 {start} → 結束 {end} · {count} 個關鍵影格"),
    "First key set. Seek to another frame and press K.": ("첫 키 설정 완료. 다른 프레임으로 이동해 K를 누르세요.", "已设置第一个关键帧。跳到另一帧按 K。", "已設定第一個關鍵影格。跳到另一影格按 K。"),
    "Current frame: start key": ("현재: 시작 키", "当前帧：起始关键帧", "目前影格：起始關鍵影格"),
    "Current frame: end key": ("현재: 종료 키", "当前帧：结束关键帧", "目前影格：結束關鍵影格"),
    "Current frame: intermediate key": ("현재: 중간 키", "当前帧：中间关键帧", "目前影格：中間關鍵影格"),
    "Generated between {start} and {end}; edit here to add a key.": (
        "{start}–{end} 사이의 생성 프레임입니다. 여기서 편집하면 키를 추가합니다.",
        "在 {start} 与 {end} 之间生成；编辑此帧会新增关键帧。",
        "在 {start} 與 {end} 之間產生；編輯此影格會新增關鍵影格。"),
    "Paint: {name}": ("칠하기: {name}", "绘制：{name}", "繪製：{name}"),
    "Erase: {name}": ("지우기: {name}", "擦除：{name}", "擦除：{name}"),
    "No brush target": ("브러시 대상 없음", "无画笔目标", "無畫筆目標"),
    "New region": ("새 영역", "新区域", "新區域"),
    "Save recovery checkpoints": ("복구 체크포인트 저장", "保存恢复检查点", "儲存復原檢查點"),
    "Recovery interval": ("복구 저장 간격", "恢复保存间隔", "復原儲存間隔"),
    "Automatically resume an interrupted run with matching source, masks and settings. Available for reviewed masks in flat video with AI clip caching; excludes automatic detection, split runs and staged LTX. Recovery files are stored beside the source video and survive Clear render cache.": (
        "원본, 마스크, 설정이 일치하는 중단 작업을 자동으로 이어갑니다. AI 클립 캐시를 사용하는 검토된 평면 영상만 지원하며 자동 탐지, 분할 작업, 단계별 LTX는 제외됩니다. 복구 파일은 원본 영상 옆에 저장되며 캐시 지우기로 삭제되지 않습니다.",
        "源文件、蒙版和设置一致时自动继续中断的任务。适用于启用 AI 片段缓存、使用已检查蒙版的普通视频；不支持自动检测、分段任务及分阶段 LTX。恢复文件保存在源视频旁，清空修复缓存时会保留。",
        "來源檔案、遮罩與設定一致時自動繼續中斷的工作。適用於啟用 AI 片段快取、使用已檢查遮罩的一般影片；不支援自動偵測、分段工作及分階段 LTX。復原檔案儲存在來源影片旁，清除修復快取時會保留。"),
    "Save recovery progress at safe frame boundaries near this interval.": (
        "이 처리 시간 간격에 가까운 안전한 프레임 경계에서 복구 진행 상황을 저장합니다.",
        "按此处理时间间隔，在安全的帧边界附近保存恢复进度。",
        "依此處理時間間隔，在安全的影格邊界附近儲存復原進度。"),
    "Reset view ({percent}%)": ("보기 초기화 ({percent}%)", "重置视图（{percent}%）", "重設檢視（{percent}%）"),
    "Wheel: zoom at the cursor. Right-drag or middle-drag: pan. Right-click without dragging: object menu or finish polygon. Reset restores the fit-to-window view. Brush size stays in source pixels.": (
        "휠: 커서 위치 확대/축소. 오른쪽 또는 가운데 버튼 드래그: 화면 이동. 드래그 없이 우클릭: 물체 메뉴 또는 다각형 완료. 초기화하면 창 맞춤 보기로 돌아갑니다. 브러시 크기는 원본 픽셀 기준입니다.",
        "滚轮：以光标位置为中心缩放。按住右键或中键拖动：平移视图。右键单击不拖动：对象菜单或完成多边形。重置后恢复适应窗口视图；画笔大小以源像素为单位。",
        "滾輪：以游標位置為中心縮放。按住右鍵或中鍵拖曳：平移檢視。右鍵單擊不拖曳：物件選單或完成多邊形。重設後恢復符合視窗檢視；畫筆大小以來源像素為單位。"),
    "C/V: decrease/increase brush diameter by 5 px.": ("C/V: 브러시 지름을 5px씩 줄이기/늘리기.", "C/V：每次减小 / 增大画笔直径 5 px。", "C/V：每次減小 / 增大畫筆直徑 5 px。"),
    "Cache folder: {folder}": ("캐시 폴더: {folder}", "缓存文件夹：{folder}", "快取資料夾：{folder}"),
    "No reusable AI clips were found in this cache folder. This run will generate them.": (
        "이 캐시 폴더에 재사용할 AI 클립이 없습니다. 이번 실행에서 생성합니다.",
        "此缓存文件夹中没有可复用的 AI 片段。本次运行将生成缓存。",
        "此快取資料夾中沒有可重用的 AI 片段。本次執行將產生快取。"),
    "Editor help": ("편집기 도움말", "编辑器帮助", "編輯器說明"),
    "Drag to resize the preview and side controls.": ("구분선을 끌어 미리보기와 옆 패널의 크기를 조절하세요.", "拖动分隔线可调整预览和侧栏的宽度。", "拖曳分隔線可調整預覽與側欄的寬度。"),
    "Select a region to inspect linked frames.": ("영역을 선택해 연결된 프레임을 확인하세요.", "选择区域以查看关联帧。", "選擇區域以查看關聯影格。"),
    "Linked frames: {start}–{end}": ("연결된 프레임: {start}–{end}", "关联帧：{start}–{end}", "關聯影格：{start}–{end}"),
    "Could not check mask continuity": ("마스크 연속성을 확인할 수 없습니다", "无法检查蒙版连续性", "無法檢查遮罩連續性"),
    "Merge selection: {count}": ("병합 선택: {count}", "合并选中区域：{count}", "合併選取區域：{count}"),
    "Reuse unchanged AI results after editing masks. Blending is replayed in order. Each source video uses a sibling <filename>.kukkiri-cache folder with its own disk budget.": (
        "마스크 편집 후 바뀌지 않은 AI 결과를 재사용하며 혼합을 순서대로 다시 수행합니다. 각 원본 영상 옆의 <파일명>.kukkiri-cache 폴더마다 설정한 용량을 사용합니다.",
        "编辑蒙版后复用未改变的 AI 结果，按顺序重新混合。每个源视频旁使用独立的 <文件名>.kukkiri-cache 文件夹，各自受所设容量限制。",
        "編輯遮罩後重用未變更的 AI 結果，依序重新混合。每個來源影片旁使用獨立的 <檔名>.kukkiri-cache 資料夾，各自受所設容量限制。"),
    "Delete cached AI clips for selected videos. Saved masks and exported videos are kept.": (
        "선택한 영상의 AI 클립 캐시를 삭제합니다. 저장한 마스크와 출력 영상은 유지됩니다.",
        "删除所选视频的 AI 片段缓存。保留已保存的蒙版和导出视频。",
        "刪除所選影片的 AI 片段快取。保留已儲存的遮罩與匯出影片。"),
    "Start fresh restoration here": ("여기서 복원 이력 새로 시작", "从此处重新开始修复", "從此處重新開始修復"),
    "Remove reset here": ("여기 재시작 지우기", "移除此处的重置点", "移除此處的重設點"),
    "Restoration resets: {frames}": ("복원 재시작: {frames}", "修复重置帧：{frames}", "修復重設影格：{frames}"),
    "Restoration resets: none": ("복원 재시작: 없음", "修复重置帧：无", "修復重設影格：無"),
    "Restoration history reset at frame {frame}.": ("{frame} 프레임에서 복원 이력을 새로 시작합니다.", "从第 {frame} 帧开始使用新的修复历史。", "從第 {frame} 影格開始使用新的修復歷史。"),
    "Removed restoration reset at frame {frame}.": ("{frame} 프레임의 복원 재시작을 지웠습니다.", "已移除第 {frame} 帧的修复重置点。", "已移除第 {frame} 影格的修復重設點。"),
    "Start new AI and blending history for this object from the current frame. Masks and object identity stay unchanged.": (
        "현재 프레임부터 이 물체의 AI 및 혼합 이력을 새로 시작합니다. 마스크와 물체 ID는 유지됩니다.",
        "从当前帧开始为此对象建立新的 AI 和混合历史，保留蒙版及对象身份。",
        "從目前影格開始為此物件建立新的 AI 與混合歷史，保留遮罩及物件身分。"),
    "Source-frame continuity: green = same region with masks; amber = history starts; gray = missing mask; red = scene cut; purple = object history reset. Actual smoothing also depends on export sampling and motion confidence.": (
        "원본 프레임 연속성: 초록 = 같은 영역의 마스크, 황색 = 이력 시작, 회색 = 마스크 없음, 빨강 = 장면 전환, 보라 = 물체 이력 재시작. 실제 평활화는 출력 샘플링 및 움직임 신뢰도에도 영향을 받습니다.",
        "源帧连续性：绿色 = 同一区域有蒙版；黄色 = 历史开始；灰色 = 缺少蒙版；红色 = 场景切换；紫色 = 对象历史重置。实际平滑还取决于导出采样和运动置信度。",
        "來源影格連續性：綠色 = 同一區域有遮罩；黃色 = 歷史開始；灰色 = 缺少遮罩；紅色 = 場景切換；紫色 = 物件歷史重設。實際平滑還取決於匯出取樣與移動信心度。"),
    "Check cache reuse": ("캐시 재사용 확인", "检查缓存复用", "檢查快取重用"),
    "Checking cache reuse…": ("캐시 재사용 확인 중…", "正在检查缓存复用…", "正在檢查快取重用…"),
    "Estimated cache reuse": ("예상 캐시 재사용", "预计缓存复用", "預估快取重用"),
    "Estimate AI clip reuse for the selected reviewed video using saved masks and cache records. No video decoding or GPU inference.": (
        "저장된 마스크와 캐시 기록으로 선택한 검토 동영상의 AI 클립 재사용을 추정합니다. 영상 디코딩이나 GPU 추론은 하지 않습니다.",
        "使用已保存的蒙版和缓存记录，估算所选已检查视频的 AI 片段复用情况，无需解码视频或 GPU 推理。",
        "使用已儲存的遮罩與快取記錄，估算所選已檢查影片的 AI 片段重用情況，無需解碼影片或 GPU 推論。"),
    "AI clips — estimated reusable: {reusable}; new: {new}; unknown: {unknown}.": (
        "AI 클립 — 예상 재사용: {reusable}, 새 작업: {new}, 미확인: {unknown}.",
        "AI 片段 — 预计可复用：{reusable}；需重新计算：{new}；未知：{unknown}。",
        "AI 片段 — 預估可重用：{reusable}；需重新計算：{new}；未知：{unknown}。"),
    "Processing frames — fully reusable: {reusable}; new work: {new}; unknown: {unknown}; passthrough: {passthrough}.": (
        "처리 프레임 — 전체 재사용: {reusable}, 새 작업: {new}, 미확인: {unknown}, 그대로 출력: {passthrough}.",
        "处理帧 — AI 结果可完全复用：{reusable}；有新计算：{new}；未知：{unknown}；无 AI 修复：{passthrough}。",
        "處理影格 — AI 結果可完全重用：{reusable}；有新計算：{new}；未知：{unknown}；無 AI 修復：{passthrough}。"),
    "Partially reusable frames: {partial}. Some objects or clips can be reused while other work in those frames must run.": (
        "일부 재사용 프레임: {partial}. 해당 프레임의 일부 물체나 클립은 재사용하지만 나머지 작업은 실행됩니다.",
        "部分可复用的帧：{partial}。这些帧中的部分对象或片段可复用，其余工作仍需执行。",
        "部分可重用的影格：{partial}。這些影格中的部分物件或片段可重用，其餘工作仍需執行。"),
    "Total processing frames: {total}; frames replayed for blending/output: {blend}.": (
        "전체 처리 프레임: {total}, 혼합/출력을 다시 수행할 프레임: {blend}.",
        "总处理帧数：{total}；需重新混合 / 输出的帧数：{blend}。",
        "總處理影格數：{total}；需重新混合 / 輸出的影格數：{blend}。"),
    "Refinement, overlap merging, temporal blending and video encoding still run.": (
        "정밀 처리, 겹침 병합, 시간 혼합 및 영상 인코딩은 계속 실행됩니다.",
        "细化、重叠合并、时序混合和视频编码仍会执行。", "細化、重疊合併、時序混合與影片編碼仍會執行。"),
    "Caching is disabled; AI clips will be recomputed.": ("캐시가 꺼져 있어 AI 클립을 다시 계산합니다.", "缓存已禁用，将重新计算 AI 片段。", "快取已停用，將重新計算 AI 片段。"),
    "No matching render history exists yet. Reuse is unknown until a render records it.": (
        "일치하는 복원 기록이 없습니다. 복원 실행으로 기록이 생기기 전에는 재사용 여부를 알 수 없습니다.",
        "尚无匹配的修复记录。完成一次修复并记录后，才能估算复用情况。",
        "尚無相符的修復記錄。完成一次修復並記錄後，才能估算重用情況。"),
    "Estimate from saved masks and recorded layouts; runtime policy, source decoding, batching and final payload checks may change actual reuse.": (
        "저장된 마스크와 배치 기록에 따른 추정치입니다. 실행 정책, 원본 디코딩, 배치 구성 및 최종 데이터 검증에 따라 실제 재사용은 달라질 수 있습니다.",
        "根据已保存的蒙版及布局记录估算。运行策略、源视频解码、批次组合和最终数据校验可能改变实际复用情况。",
        "根據已儲存的遮罩及配置記錄估算。執行策略、來源影片解碼、批次組合與最終資料驗證可能改變實際重用情況。"),
    'Object: {name}. R{number} is a region label; this object keeps the same identity across frames.': (
        '물체: {name}. R{number}은 영역 표시이며 이 물체는 프레임 전체에서 같은 ID를 유지합니다.',
        '对象：{name}。R{number} 是区域标记；该对象在各帧中保持同一身份。',
        '物件：{name}。R{number} 是區域標記；該物件在各影格中保持同一身分。'),
    'Independent region. Link its tracks into a named object to share identity across frames.': (
        '독립 영역입니다. 이름 있는 물체에 트랙을 연결하여 프레임 간 ID를 공유하세요.',
        '独立区域。将其轨迹关联到命名对象，可在各帧中共用同一身份。',
        '獨立區域。將其軌跡關聯至命名物件，可在各影格中共用同一身分。'),
    "Linking regions into object…": ("영역을 물체에 연결 중…", "正在将区域关联为同一对象…", "正在將區域關聯為同一物件…"),
    "Choose the target object, Ctrl-click its detector tracks in the list, then Link. Selected tracks become one editable object in the review period; their separate rows are removed there. Undo and original detections remain available.": (
        "대상 물체를 선택하고 목록의 탐지 트랙을 Ctrl-클릭한 뒤 연결하세요. 검토 구간에서 하나의 편집 가능한 물체가 되며 별도 행은 제거됩니다. 실행 취소와 원래 탐지는 유지됩니다.",
        "选择目标对象，在列表中按住 Ctrl 选择其检测轨迹，再点击关联。所选轨迹在检查时段内成为一个可编辑对象，原独立行会移除；仍可撤销或恢复原始检测。",
        "選擇目標物件，在清單中按住 Ctrl 選取其偵測軌跡，再點擊關聯。所選軌跡在檢查時段內成為一個可編輯物件，原獨立列會移除；仍可復原或還原原始偵測。"),
    "Linked {count} detector tracks into {name}. One editable object; separate source rows removed in this period. Missing/hidden frames stay empty. Undo is available.": (
        "탐지 트랙 {count}개를 {name}에 연결했습니다. 하나의 편집 가능한 물체이며 이 구간의 별도 원본 행은 제거됐습니다. 누락/숨김 프레임은 비어 있습니다. 실행 취소할 수 있습니다.",
        "已将 {count} 条检测轨迹关联到“{name}”，合为一个可编辑对象；本时段内的独立来源行已移除。缺失 / 隐藏帧仍为空，可以撤销。",
        "已將 {count} 條偵測軌跡關聯至「{name}」，合為一個可編輯物件；本時段內的獨立來源列已移除。缺失 / 隱藏影格仍為空，可復原。"),
    "Reuse restored AI clips": ("복원된 AI 클립 재사용", "复用已修复的 AI 片段", "重用已修復的 AI 片段"),
    "Render cache budget": ("복원 캐시 용량", "修复缓存容量", "修復快取容量"),
    "Clear render cache": ("복원 캐시 지우기", "清空修复缓存", "清除修復快取"),
    "Clearing render cache…": ("복원 캐시 지우는 중…", "正在清空修复缓存…", "正在清除修復快取…"),
    "Render cache cleared.": ("복원 캐시를 지웠습니다.", "修复缓存已清空。", "修復快取已清除。"),
    "Reuse unchanged AI results after editing masks. Blending is replayed in order to preserve temporal history. Cached clips use the selected disk budget.": (
        "마스크 편집 후 바뀌지 않은 AI 결과를 재사용합니다. 시간 이력을 유지하도록 혼합을 순서대로 다시 수행합니다. 선택한 디스크 용량을 사용합니다.",
        "编辑蒙版后复用未改变的 AI 结果。按顺序重新混合以保持时序历史。缓存片段使用所设磁盘容量。",
        "編輯遮罩後重用未變更的 AI 結果。依序重新混合以保留時序歷史。快取片段使用所設磁碟容量。"),
    "Delete cached AI clips. Saved masks and exported videos are kept.": (
        "캐시된 AI 클립을 삭제합니다. 저장된 마스크와 내보낸 동영상은 유지됩니다.",
        "删除缓存的 AI 片段。保留已保存的蒙版和导出视频。", "刪除快取的 AI 片段。保留已儲存的遮罩與匯出影片。"),
    "Some cached clips could not be removed. Check folder permissions and try again.": (
        "일부 캐시 클립을 지울 수 없습니다. 폴더 권한을 확인하고 다시 시도하세요.",
        "部分缓存片段无法删除。请检查文件夹权限后重试。", "部分快取片段無法刪除。請檢查資料夾權限後重試。"),
    "Export mask coverage": ("내보내기 마스크 범위", "导出蒙版覆盖范围", "匯出遮罩涵蓋範圍"),
    "Preview export coverage (orange)": ("내보내기 범위 미리보기 (주황)", "预览导出覆盖范围（橙色）", "預覽匯出涵蓋範圍（橘色）"),
    "Orange shows export coverage beyond green masks, including normal feathering and extra expansion. Erased areas stay protected; named or animated masks keep exact outlines. Updates after a brush stroke. Saved detection masks stay unchanged.": (
        "주황색은 녹색 마스크 밖의 내보내기 범위이며 기본 페더링과 추가 확장을 포함합니다. 지운 영역은 보호되며 이름 있는 물체와 애니메이션 마스크는 정확한 윤곽을 유지합니다. 브러시 획 이후 갱신됩니다. 저장된 탐지 마스크는 바뀌지 않습니다.",
        "橙色显示绿色蒙版之外的导出覆盖范围，包含默认羽化和额外扩展。擦除区域保持受保护；命名对象或动画蒙版保持精确轮廓。笔画结束后更新；不修改已保存的检测蒙版。",
        "橘色顯示綠色遮罩之外的匯出涵蓋範圍，包含預設羽化與額外擴展。擦除區域保持受保護；命名物件或動畫遮罩保持精確輪廓。筆畫結束後更新；不修改已儲存的偵測遮罩。"),
    "Loading mask project…": ("마스크 프로젝트 읽는 중…", "正在加载蒙版方案…", "正在載入遮罩方案…"),
    "Saving mask project…": ("마스크 프로젝트 저장 중…", "正在保存蒙版方案…", "正在儲存遮罩方案…"),
    "Mosaic detector": ("모자이크 탐지기", "马赛克检测器", "馬賽克偵測器"),
    "RF-DETR (default)": ("RF-DETR (기본)", "RF-DETR（默认）", "RF-DETR（預設）"),
    "Custom YOLO segmentation (.pt)": ("사용자 YOLO 분할 (.pt)", "自定义 YOLO 分割模型（.pt）", "自訂 YOLO 分割模型（.pt）"),
    "Custom mosaic-trained YOLO .pt checkpoint": ("모자이크로 학습한 YOLO .pt 파일", "经过马赛克训练的 YOLO .pt 模型文件", "經過馬賽克訓練的 YOLO .pt 模型檔"),
    "Choose mosaic detector checkpoint": ("모자이크 탐지기 파일 선택", "选择马赛克检测模型", "選擇馬賽克偵測模型"),
    "Detector choice does not change the restoration model. Lada presets download on first use. Redetect and Save to use new detections. A different detector creates a separate mask file.": (
        "탐지기를 바꿔도 복원 모델은 바뀌지 않습니다. Lada는 처음 사용할 때 다운로드합니다. 새 탐지를 쓰려면 다시 탐지하고 저장하세요. 다른 탐지기는 별도 마스크 파일을 만듭니다.",
        "检测器不影响修复模型。Lada 预设首次使用时下载。重新检测并保存后使用新结果；更换检测器会创建独立蒙版文件。",
        "偵測器不影響修復模型。Lada 預設首次使用時下載。重新偵測並儲存後使用新結果；更換偵測器會建立獨立遮罩檔案。"),
    "Mask project variants": ("마스크 프로젝트 버전", "蒙版方案", "遮罩方案"),
    "Save mask project as…": ("마스크 프로젝트 다른 이름으로 저장…", "蒙版另存为…", "遮罩另存為…"),
    "Active mask file: {name}": ("사용 중인 마스크: {name}", "当前蒙版文件：{name}", "目前遮罩檔案：{name}"),
    "Mask variant saved. Save/close to attach this file to the queue.": (
        "마스크 버전을 저장했습니다. 저장 후 닫으면 이 파일을 대기열에 연결합니다.", "蒙版方案已保存。点击保存并关闭后，队列将使用此文件。", "遮罩方案已儲存。點擊儲存並關閉後，佇列將使用此檔案。"),
    "Carry mode": ("전달 방식", "沿用方式", "沿用方式"),
    "Auto (existing behavior)": ("자동 (기존 동작)", "自动（原有行为）", "自動（原有行為）"),
    "Correction only": ("수동 수정만", "仅沿用手动修正", "僅沿用手動修正"),
    "Selected mask exactly": ("선택 마스크 그대로", "完整复制所选蒙版", "完整複製所選遮罩"),
    "Applies to F and Shift+F. Correction only carries drawings/erasures onto the destination mask. Selected mask exactly replaces that region's destination mask. Other regions are kept.": (
        "F와 Shift+F에 적용합니다. 수동 수정만은 대상 마스크에 그리기/지우기만 전달합니다. 선택 마스크 그대로는 해당 영역의 대상 마스크를 교체합니다. 다른 영역은 유지됩니다.",
        "适用于 F 和 Shift+F。仅沿用手动修正：将绘制 / 擦除部分叠加到目标帧蒙版。完整复制所选蒙版：替换该区域在目标帧的蒙版。其他区域保留。",
        "適用於 F 與 Shift+F。僅沿用手動修正：將繪製 / 擦除部分套用至目標影格遮罩。完整複製所選遮罩：替換該區域在目標影格的遮罩。其他區域保留。"),
    "Carry forward using Carry mode. If already on a later frame, apply here; otherwise advance one frame. Other regions are kept. No motion estimation.": (
        "선택한 전달 방식으로 앞으로 전달합니다. 이미 나중 프레임이면 현재 프레임에 적용하고, 아니면 한 프레임 진행합니다. 다른 영역은 유지되며 움직임은 추정하지 않습니다.",
        "按所选沿用方式向后续帧应用。若已前进则应用到当前帧，否则前进一帧。保留其他区域，不估计运动。",
        "依所選沿用方式向後續影格套用。若已前進則套用至目前影格，否則前進一影格。保留其他區域，不估計移動。"),
    "Carry backward using Carry mode. If already on an earlier frame, apply here; otherwise step back one frame. Other regions are kept. No motion estimation; Undo is available.": (
        "선택한 전달 방식으로 이전에 전달합니다. 이미 앞 프레임이면 현재 프레임에 적용하고, 아니면 한 프레임 뒤로 이동합니다. 다른 영역은 유지되며 움직임은 추정하지 않습니다. 실행 취소할 수 있습니다.",
        "按所选沿用方式向之前的帧应用。若已后退则应用到当前帧，否则后退一帧。保留其他区域，不估计运动，可以撤销。",
        "依所選沿用方式向之前的影格套用。若已後退則套用至目前影格，否則後退一影格。保留其他區域，不估計移動，可以復原。"),
    "No drawing/erasing correction is recorded here. Paint or erase first, or choose Selected mask exactly.": (
        "기록된 그리기/지우기 수정이 없습니다. 먼저 칠하거나 지우거나, 선택 마스크 그대로를 선택하세요.",
        "此处没有可沿用的绘制 / 擦除记录。请先画笔修正，或选择“完整复制所选蒙版”。",
        "此處沒有可沿用的繪製 / 擦除記錄。請先用畫筆修正，或選擇「完整複製所選遮罩」。"),
    "For animated masks, use T to resize or paint to edit a key. Remove animation before clearing the whole silhouette.": (
        "애니메이션 마스크는 T로 크기를 바꾸거나 칠해 키를 편집하세요. 전체 윤곽을 지우려면 먼저 애니메이션을 제거하세요.",
        "动画蒙版可用 T 缩放或用画笔编辑关键帧。若需清空整个轮廓，请先移除动画。", "動畫遮罩可用 T 縮放或用畫筆編輯關鍵影格。若需清空整個輪廓，請先移除動畫。"),
    "Position / size keyframes": ("위치 / 크기 키프레임", "位置 / 大小关键帧", "位置 / 大小關鍵影格"),
    "Add / update motion key (K)": ("모션 키 추가 / 갱신 (K)", "添加 / 更新运动关键帧（K）", "新增 / 更新移動關鍵影格（K）"),
    "Remove animation; restore original masks": ("애니메이션 제거; 원래 마스크 복원", "移除动画，恢复原蒙版", "移除動畫，還原原遮罩"),
    "Move / resize mask (T)": ("마스크 이동 / 크기 조절 (T)", "移动 / 缩放蒙版（T）", "移動 / 縮放遮罩（T）"),
    "Motion key: {frame}": ("모션 키: {frame}", "运动关键帧：{frame}", "移動關鍵影格：{frame}"),
    "Select a mask and press K to start animation.": ("마스크를 선택하고 K로 애니메이션을 시작하세요.", "选择蒙版，按 K 开始动画。", "選取遮罩，按 K 開始動畫。"),
    "Outside the animation span. K adds an endpoint here.": ("애니메이션 구간 밖입니다. K로 끝점을 추가합니다.", "当前位于动画区间外，按 K 在此添加端点。", "目前位於動畫區間外，按 K 在此新增端點。"),
    "Interpolated frames {start}–{end}; edit here to add a key.": ("{start}–{end} 보간 구간; 여기서 편집하면 키가 추가됩니다.", "第 {start}–{end} 帧之间正在插值；在此编辑即可新增关键帧。", "第 {start}–{end} 影格之間正在插值；在此編輯即可新增關鍵影格。"),
    "K sets a position/size key. Jump to another frame and press K, then M to move or T to resize using corner handles. Frames between keys interpolate. Editing an intermediate frame adds a key; Undo is available.": (
        "K로 위치/크기 키를 설정합니다. 다른 프레임에서 K를 누른 뒤 M으로 이동하거나 T의 모서리로 크기를 조절하세요. 키 사이가 보간됩니다. 중간 프레임 편집은 키를 추가하며 실행 취소할 수 있습니다.",
        "按 K 设置位置 / 大小关键帧。跳到另一帧按 K，再用 M 移动或 T 拖动角点缩放。关键帧之间自动插值；编辑中间帧会新增关键帧，支持撤销。",
        "按 K 設定位置 / 大小關鍵影格。跳至另一影格按 K，再用 M 移動或 T 拖曳角點縮放。關鍵影格之間自動插值；編輯中間影格會新增關鍵影格，支援復原。"),
    "Animation enabled: moving, resizing or painting here updates a motion key; surrounding frames interpolate.": (
        "애니메이션 사용 중: 이동, 크기 조절, 칠하기는 모션 키를 갱신하며 주변 프레임이 보간됩니다.",
        "动画已启用：在此移动、缩放或涂抹会更新运动关键帧，周围帧随之插值。", "動畫已啟用：在此移動、縮放或塗抹會更新移動關鍵影格，周圍影格隨之插值。"),
    "Motion key updated at frame {frame}; surrounding frames interpolate. Undo is available; Save keeps the animation.": (
        "프레임 {frame}의 모션 키를 갱신했습니다. 주변 프레임이 보간됩니다. 실행 취소 및 저장할 수 있습니다.",
        "已更新第 {frame} 帧的运动关键帧，周围帧随之插值。可以撤销；保存后保留动画。", "已更新第 {frame} 影格的移動關鍵影格，周圍影格隨之插值。可以復原；儲存後保留動畫。"),
    "Select a region with a visible mask to start animation": ("보이는 마스크가 있는 영역을 선택하세요", "请选择有可见蒙版的区域以开始动画", "請選取有可見遮罩的區域以開始動畫"),
    "A motion key needs a nonempty mask": ("모션 키에는 비어 있지 않은 마스크가 필요합니다", "运动关键帧需要非空蒙版", "移動關鍵影格需要非空遮罩"),
    "Motion keys cannot cross a scene cut; use separate regions": ("모션 키는 장면 전환을 넘을 수 없습니다. 별도 영역을 사용하세요", "运动关键帧不能跨越切镜，请使用独立区域", "移動關鍵影格不能跨越切鏡，請使用獨立區域"),
    "Use motion keys for this animation; remove animation before optical-flow tracking.": ("이 애니메이션에는 모션 키를 사용하세요. 광학 흐름 추적 전 애니메이션을 제거하세요.", "请用运动关键帧调整动画；如需光流跟踪，请先移除动画。", "請用移動關鍵影格調整動畫；如需光流追蹤，請先移除動畫。"),
    "Object name": ("물체 이름", "对象名称", "物件名稱"),
    "Rename object": ("물체 이름 변경", "重命名对象", "重新命名物件"),
    "Delete object / region (Delete)": ("물체 / 영역 삭제 (Delete)", "删除对象 / 区域（Delete）", "刪除物件 / 區域（Delete）"),
    "A/D: frame · S/R: select/rectangle · M/T: move/resize · K: motion key · B/E: paint/erase · C/V: brush size · F/Shift+F: carry · Delete: remove · Ctrl+Z/Y: undo/redo": (
        "A/D: 프레임 · S/R: 선택/사각형 · M/T: 이동/크기 · K: 모션 키 · B/E: 칠하기/지우기 · C/V: 브러시 · F/Shift+F: 전달 · Delete: 삭제 · Ctrl+Z/Y: 실행 취소/다시 실행",
        "A/D：逐帧 · S/R：选择/矩形 · M/T：移动/缩放 · K：运动关键帧 · B/E：画笔/橡皮 · C/V：笔刷大小 · F/Shift+F：沿用 · Delete：删除 · Ctrl+Z/Y：撤销/重做",
        "A/D：逐影格 · S/R：選取/矩形 · M/T：移動/縮放 · K：移動關鍵影格 · B/E：畫筆/橡皮 · C/V：筆刷大小 · F/Shift+F：沿用 · Delete：刪除 · Ctrl+Z/Y：復原/重做"),
    "Moving object identity": ("움직이는 물체 ID", "移动对象身份", "移動物件身分"),
    "Name, e.g. Object A": ("이름 (예: 물체 A)", "名称，例如：对象 A", "名稱，例如：物件 A"),
    "New object / copy selected masks": ("새 물체 / 선택 마스크 복사", "新建对象 / 复制所选蒙版", "新增物件 / 複製所選遮罩"),
    "Link selected masks to this object": ("선택 마스크를 이 물체에 연결", "将所选蒙版关联到此对象", "將所選遮罩關聯至此物件"),
    "Paint/draw into this object": ("이 물체에 칠하기/그리기", "涂抹 / 绘制到此对象", "塗抹 / 繪製至此物件"),
    "Redraw object mask: this frame": ("현재 프레임의 물체 마스크 다시 그리기", "重画此对象：当前帧", "重畫此物件：目前影格"),
    "Hidden from current frame through end": ("현재부터 끝 프레임까지 숨김", "从当前帧至终点标记为隐藏", "從目前影格至終點標記為隱藏"),
    "Visible again: clear hidden interval": ("다시 표시: 숨김 구간 지우기", "恢复可见：清除隐藏区间", "恢復可見：清除隱藏區間"),
    "Bring this object to front": ("이 물체를 앞으로", "将此对象置于最前", "將此物件置於最前"),
    "Selected object": ("선택한 물체", "所选对象", "所選物件"),
    "New object name": ("새 물체 이름", "新对象名称", "新物件名稱"),
    "Retain appearance across hidden gaps": ("숨김 구간의 외형 기억 시간", "隐藏期间的外观记忆时限", "隱藏期間的外觀記憶時限"),
    "Hidden interval end frame (included)": ("숨김 끝 프레임 (포함)", "隐藏终点帧（包含）", "隱藏終點影格（包含）"),
    "No object selected": ("물체 선택 안 됨", "未选择对象", "未選取物件"),
    "Object hidden": ("물체 숨김", "对象隐藏", "物件隱藏"),
    "Define each object's estimated extent separately, even when masks overlap. Front priority clips covered pixels; mark fully hidden intervals. Object bounds keep restoration crops stable when detector blobs merge or split. Link reappearing fragments to the same object. Appearance reuse requires temporal smoothing and may need correction after pose changes.": (
        "마스크가 겹쳐도 물체의 추정 범위를 따로 정의하세요. 앞쪽 우선순위로 가려진 픽셀을 제외하고 완전히 가려진 구간을 표시하세요. 감지 영역이 합쳐지거나 나뉘어도 물체 범위로 복원 크롭을 유지합니다. 다시 나타난 마스크는 같은 물체에 연결하세요. 외형 재사용은 시간적 안정화가 필요하며 자세 변화 후 수정이 필요할 수 있습니다.",
        "即使蒙版重叠，也请分别定义各对象的估计范围。前景优先级会裁掉被遮挡像素；完全隐藏时请标记区间。检测区域合并或分裂时，对象范围仍用于保持修复裁剪稳定。重新出现的蒙版可关联到同一对象。外观复用需要开启时序平滑，姿态变化后可能需要修正。",
        "即使遮罩重疊，也請分別定義各物件的估計範圍。前景優先級會裁掉被遮擋像素；完全隱藏時請標記區間。偵測區域合併或分裂時，物件範圍仍用於保持修復裁剪穩定。重新出現的遮罩可關聯至同一物件。外觀重用需要開啟時序平滑，姿態變化後可能需要修正。"),
    "Object overlap: front priority owns shared pixels. Keep different object identities separate.": (
        "물체 겹침: 앞쪽 물체가 공통 픽셀을 소유합니다. 다른 물체 ID는 분리해 두세요.",
        "对象重叠：前景优先级决定重叠像素归属。请保留不同对象的独立身份。",
        "物件重疊：前景優先級決定重疊像素歸屬。請保留不同物件的獨立身分。"),
    "Object created. Redraw its visible mask where detector objects overlap, and reuse its identity after hidden frames.": (
        "물체를 만들었습니다. 감지 영역이 겹치는 곳은 마스크를 수정하고 가림 후에도 같은 ID를 사용하세요.",
        "已创建对象。检测区域重叠时可重画对象蒙版，隐藏后重新出现时继续使用同一身份。",
        "已建立物件。偵測區域重疊時可重畫物件遮罩，隱藏後重新出現時繼續使用同一身分。"),
    "Masks linked to the same object. Missing/hidden frames stay unpainted; appearance can reconnect within the memory limit.": (
        "마스크를 같은 물체에 연결했습니다. 누락/숨김 프레임에는 그리지 않으며 기억 시간 안에 외형을 다시 사용할 수 있습니다.",
        "蒙版已关联到同一对象。缺失 / 隐藏帧不会补画对象；在记忆时限内可重新衔接外观。",
        "遮罩已關聯至同一物件。缺失 / 隱藏影格不會補畫物件；在記憶時限內可重新銜接外觀。"),
    "Hidden/no mask here. The same object can reconnect appearance from frame {before} to {after}; nothing is painted in the gap.": (
        "숨김/마스크 없음. 같은 물체의 외형을 {before}에서 {after} 프레임으로 연결할 수 있습니다. 빈 구간에는 그리지 않습니다.",
        "此处隐藏 / 无蒙版。同一对象可从第 {before} 帧向第 {after} 帧衔接外观；中间区间不会补画对象。",
        "此處隱藏 / 無遮罩。同一物件可從第 {before} 格向第 {after} 格銜接外觀；中間區間不會補畫物件。"),
    "Object reappears: eligible to reuse appearance from frame {frame}.": (
        "물체 재등장: {frame} 프레임의 외형을 재사용할 수 있습니다.",
        "对象重新出现：可复用第 {frame} 帧的外观。", "物件重新出現：可重用第 {frame} 格的外觀。"),
    "Enter an object name": ("물체 이름을 입력하세요", "请输入对象名称", "請輸入物件名稱"),
    "Choose ordinary regions or create an empty object": ("일반 영역을 선택하거나 빈 물체를 만드세요", "请选择普通区域，或创建空对象", "請選取一般區域，或建立空物件"),
    "Select an object first": ("먼저 물체를 선택하세요", "请先选择对象", "請先選取物件"),
    "Different objects cannot be linked together": ("다른 물체는 함께 연결할 수 없습니다", "不能将不同对象关联为同一对象", "不能將不同物件關聯為同一物件"),
    "Different objects cannot be merged; keep their identities separate": (
        "다른 물체는 병합할 수 없습니다. ID를 분리해 두세요.", "不能合并不同对象，请保留各自身份", "不能合併不同物件，請保留各自身分"),
    "Select mask regions to link to this object": ("이 물체에 연결할 마스크를 선택하세요", "请选择要关联到此对象的蒙版区域", "請選取要關聯至此物件的遮罩區域"),
    "Selected region has no masks in this period": ("선택한 영역은 이 구간에 마스크가 없습니다", "所选区域在此时段没有蒙版", "所選區域在此時段沒有遮罩"),
    "Redetect review period — replace edits": ("검토 구간 다시 감지 — 편집 교체", "重新检测整个检查时段（替换编辑）", "重新偵測整個檢查時段（取代編輯）"),
    "Fresh detection replaces all custom masks and object assignments in the review period. Other periods are kept. Undo is available. Wait for GPU restoration to finish first.": (
        "새 감지가 검토 구간의 사용자 마스크와 물체 연결을 모두 교체합니다. 다른 구간은 유지되며 실행 취소가 가능합니다. GPU 복원이 끝난 뒤 실행하세요.",
        "重新检测会替换检查时段内的全部自定义蒙版和对象关联，保留其他时段。支持撤销。请等待当前 GPU 修复结束后再执行。",
        "重新偵測會取代檢查時段內的全部自訂遮罩和物件關聯，保留其他時段。支援復原。請等候目前 GPU 修復結束後再執行。"),
    "Clear cut": ("구간 지우기", "清除截取", "清除截取"),
    "Clear selected videos' cut ranges and their saved defaults. They return to Waiting for full-length export. Reviewed masks and previous outputs are kept. Available when the queue is idle.": (
        "선택한 동영상의 구간과 저장된 기본 구간을 지웁니다. 전체 길이 출력 대기 상태로 돌아갑니다. 검토한 마스크와 기존 출력은 유지됩니다. 대기열이 유휴 상태일 때 사용할 수 있습니다.",
        "清除所选视频的截取时段及保存的默认时段，恢复为等待状态以导出完整视频。保留已检查蒙版和之前的输出。队列空闲时可用。",
        "清除所選影片的截取時段及儲存的預設時段，恢復為等待狀態以匯出完整影片。保留已檢查遮罩和先前的輸出。佇列閒置時可用。"),
    "Cuts cleared and saved defaults removed. Press Start to export the full video.": (
        "구간과 저장된 기본값을 지웠습니다. 전체 동영상을 출력하려면 시작을 누르세요.",
        "已清除截取时段及保存的默认值，点击开始可导出完整视频。",
        "已清除截取時段及儲存的預設值，點擊開始可匯出完整影片。"),
    "Source-frame continuity: green = same region with masks; amber = history starts; gray = missing mask; red = scene cut. Actual smoothing also depends on export sampling and motion confidence.": (
        "원본 프레임 연속성: 녹색 = 같은 영역의 마스크, 노란색 = 이전 결과 누적 시작, 회색 = 마스크 없음, 빨간색 = 장면 전환. 실제 안정화는 출력 샘플링과 움직임 신뢰도에도 영향을 받습니다.",
        "原视频帧连续性：绿色＝同一区域有蒙版；黄色＝历史起点；灰色＝缺少蒙版；红色＝切镜。实际平滑还取决于导出采样和运动置信度。",
        "原影片影格連續性：綠色＝同一區域有遮罩；黃色＝歷史起點；灰色＝缺少遮罩；紅色＝切鏡。實際平滑還取決於匯出取樣和運動信心值。"),
    "Temporal smoothing is off for export; the strip shows mask continuity only.": (
        "출력 안정화가 꺼져 있습니다. 막대는 마스크 연속성만 표시합니다.", "导出时序平滑已关闭；此条仅显示蒙版连续性。", "匯出時序平滑已關閉；此條僅顯示遮罩連續性。"),
    "Export smoothing: up to {percent}% previous output. Links show eligibility, not measured blending weights.": (
        "출력 안정화: 이전 결과를 최대 {percent}% 반영합니다. 연결 표시는 적용 가능 여부이며 실제 혼합 비율이 아닙니다.",
        "导出平滑：上一帧结果最多占 {percent}%。连线表示可使用历史结果，不代表实测混合权重。",
        "匯出平滑：上一影格結果最多占 {percent}%。連線表示可使用歷史結果，不代表實測混合權重。"),
    "Could not check mask continuity: {error}": ("마스크 연속성 확인 실패: {error}", "无法检查蒙版连续性：{error}", "無法檢查遮罩連續性：{error}"),
    "Select a region to inspect linked frames. Ctrl-click boxes or list rows to select several for merging.": (
        "영역을 선택해 연결된 프레임을 확인하세요. Ctrl+클릭으로 상자나 목록 행을 여러 개 선택해 병합할 수 있습니다.",
        "选择一个区域查看关联帧。按住 Ctrl 点击画面框或列表行，可多选后合并。",
        "選取一個區域查看關聯影格。按住 Ctrl 點擊畫面框或清單列，可多選後合併。"),
    "Excluded region: no restoration or smoothing history.": ("제외된 영역: 복원 및 이전 결과 누적 없음.", "已排除区域：不会修复或累计平滑历史。", "已排除區域：不會修復或累積平滑歷史。"),
    "Checking mask continuity…": ("마스크 연속성 확인 중…", "正在检查蒙版连续性…", "正在檢查遮罩連續性…"),
    "Frame {frame}: no mask here; history is interrupted.": ("프레임 {frame}: 마스크가 없어 누적이 중단됩니다.", "第 {frame} 帧：没有蒙版，历史在此中断。", "第 {frame} 格：沒有遮罩，歷史在此中斷。"),
    "Linked masks: frames {start}–{end} ({begin:.3f}–{finish:.3f}s).": (
        "연결된 마스크: 프레임 {start}–{end} ({begin:.3f}–{finish:.3f}초).",
        "关联蒙版：第 {start}–{end} 帧（{begin:.3f}–{finish:.3f} 秒）。",
        "關聯遮罩：第 {start}–{end} 格（{begin:.3f}–{finish:.3f} 秒）。"),
    "Frame {frame}: history starts here.": ("프레임 {frame}: 누적 시작점입니다.", "第 {frame} 帧：历史从这里开始。", "第 {frame} 格：歷史從這裡開始。"),
    "Frame {frame}: eligible for previous-frame smoothing history.": (
        "프레임 {frame}: 이전 복원 결과를 안정화에 사용할 수 있습니다.",
        "第 {frame} 帧：可使用上一帧修复结果进行平滑。", "第 {frame} 格：可使用上一影格修復結果進行平滑。"),
    "Merge selection: {count} regions. Ctrl-click boxes or list rows; checkboxes enable restoration.": (
        "병합 선택: {count}개 영역. Ctrl+클릭으로 상자나 목록을 선택하세요. 체크박스는 복원 활성화용입니다.",
        "已选 {count} 个区域待合并。按住 Ctrl 点击画面框或列表行进行多选；勾选框用于启用修复。",
        "已選 {count} 個區域待合併。按住 Ctrl 點擊畫面框或清單列進行多選；核取方塊用於啟用修復。"),
    "Merged into {region}: one shared region identity. Gaps and cuts still interrupt history.": (
        "{region}으로 병합해 같은 영역 ID를 공유합니다. 빈 프레임과 장면 전환에서는 누적이 중단됩니다.",
        "已合并为 {region}，现在共享同一区域身份。缺帧和切镜仍会中断历史。",
        "已合併為 {region}，現在共用同一區域身分。缺格和切鏡仍會中斷歷史。"),
    "Queue again": ("다시 대기열에 추가", "重新排队", "重新排隊"),
    "When idle, put selected finished videos back in Waiting. Keep their cut ranges and reviewed masks, then press Start to use the current settings. Previous output files are kept.": (
        "대기열이 유휴 상태일 때 선택한 완료 동영상을 대기 상태로 되돌립니다. 구간과 검토한 마스크를 유지하며, 시작을 누르면 현재 설정을 사용합니다. 기존 출력 파일은 보존됩니다.",
        "队列空闲时，将选中的已完成视频恢复为等待状态，保留截取时段和已检查蒙版。点击开始后使用当前设置处理，并保留之前的输出文件。",
        "佇列閒置時，將選取的已完成影片恢復為等待狀態，保留截取時段和已檢查遮罩。點擊開始後使用目前設定處理，並保留先前的輸出檔案。"),
    "Queued again. Adjust settings, then press Start. Cut ranges and reviewed masks are kept.": (
        "다시 대기열에 추가했습니다. 설정을 조정한 뒤 시작을 누르세요. 구간과 검토한 마스크는 유지됩니다.",
        "已重新排队。调整设置后点击开始，保留原截取时段和已检查蒙版。",
        "已重新排隊。調整設定後點擊開始，保留原截取時段和已檢查遮罩。"),
    "Off": ("끄기", "关闭", "關閉"),
    "Temporal smoothing": ("시간적 안정화", "时序平滑", "時序平滑"),
    "Maximum influence of the previous restored frame after motion alignment. Try 40% to reduce texture flicker. Higher values may soften detail and add processing time. Cuts, gaps and unreliable motion reduce or reset history.": (
        "움직임 정렬 후 이전 복원 프레임의 최대 반영 비율입니다. 질감 깜빡임을 줄이려면 40%부터 시도하세요. 높으면 디테일이 부드러워지고 처리 시간이 늘 수 있습니다. 장면 전환, 누락, 불확실한 움직임에서는 이전 결과의 반영을 줄이거나 초기화합니다.",
        "运动对齐后上一帧修复结果的最大权重。建议先用 40% 减少纹理闪烁。过高可能使细节变软并增加耗时。遇到切镜、间断或不可靠运动时，会降低或重置历史权重。",
        "運動對齊後上一影格修復結果的最大權重。建議先用 40% 減少紋理閃爍。過高可能使細節變軟並增加耗時。遇到切鏡、間斷或不可靠運動時，會降低或重設歷史權重。"),
    "If the selected region does not cover the brush, erasing selects a mask on the current frame. Eraser drags can start outside a mask.": (
        "선택한 영역이 브러시 아래에 없으면 지우개가 현재 프레임의 마스크를 선택합니다. 마스크 바깥에서 드래그를 시작할 수 있습니다.",
        "若所选区域未覆盖笔刷，橡皮会选择当前帧笔刷下的蒙版。可以从蒙版外开始拖动擦除。",
        "若所選區域未覆蓋筆刷，橡皮會選取目前影格筆刷下的遮罩。可以從遮罩外開始拖曳擦除。"),
    "Edited {region} on frame {frame}. Undo is available; Save keeps the change.": (
        "프레임 {frame}의 {region}을 수정했습니다. 실행 취소가 가능하며 저장하면 변경이 유지됩니다.",
        "已编辑第 {frame} 帧的 {region}。可以撤销；保存后保留更改。",
        "已編輯第 {frame} 格的 {region}。可以復原；儲存後保留變更。"),
    "Custom confidence": ("사용자 지정 신뢰도", "自定义置信度", "自訂信心門檻"),
    "Detection confidence": ("감지 신뢰도", "检测置信度", "偵測信心門檻"),
    "Lower values find more uncertain regions and may produce false detections. Overrides sensitivity; rerun detection to update saved masks.": (
        "낮을수록 불확실한 영역을 더 찾지만 오탐이 늘 수 있습니다. 민감도 설정보다 우선하며 저장된 마스크를 바꾸려면 감지를 다시 실행하세요.",
        "数值越低，越容易检出不确定区域，也会增加误检。此值覆盖灵敏度预设；须重新运行检测才能更新已保存的蒙版。",
        "數值越低，越容易檢出不確定區域，也會增加誤判。此值優先於靈敏度預設；須重新執行偵測才能更新已儲存的遮罩。"),
    "Track manual corrections": ("수동 수정 추적", "跟踪手动修正", "追蹤手動修正"),
    "All manually edited frames in interval": ("구간 내 모든 수동 편집 프레임", "区间内所有手动编辑帧", "區間內所有手動編輯影格"),
    "Current edited frame only": ("현재 편집 프레임만", "仅当前编辑帧", "僅目前編輯影格"),
    "Track start (included)": ("추적 시작 (포함)", "跟踪起点（包含）", "追蹤起點（包含）"),
    "Track end (excluded)": ("추적 끝 (제외)", "跟踪终点（不包含）", "追蹤終點（不包含）"),
    "Correction anchors": ("수정 기준 프레임", "修正参考帧", "修正參考影格"),
    "Track corrections forward / backward": ("수정 내용을 앞뒤로 추적", "向前 / 向后跟踪修正", "向前 / 向後追蹤修正"),
    "Select a region and edit a few frames. Track only its manual corrections through this interval. Original-video times: seconds, mm:ss or hh:mm:ss. Stops at scene cuts or uncertain motion; review the result. Undo is available.": (
        "영역을 선택하고 몇 프레임을 수정하세요. 이 구간에서 수동 수정만 추적합니다. 원본 시간: 초, mm:ss 또는 hh:mm:ss. 장면 전환이나 불확실한 움직임에서 멈춥니다. 결과를 검토하세요. 실행 취소가 가능합니다.",
        "选择一个区域并编辑几帧，将其手动修正跟踪到指定区间。原视频时间可用秒、分:秒或时:分:秒。遇到切镜或不可靠运动时停止，请检查结果。支持撤销。",
        "選取一個區域並編輯幾格，將其手動修正追蹤至指定區間。原影片時間可用秒、分:秒或時:分:秒。遇到切鏡或不可靠運動時停止，請檢查結果。支援復原。"),
    "Select a region to propagate": ("추적할 영역을 선택하세요", "请选择要跟踪的区域", "請選取要追蹤的區域"),
    "Track times must satisfy 0 <= start < end <= {duration:.6f}s. Use seconds, mm:ss or hh:mm:ss.": (
        "0 <= 시작 < 끝 <= {duration:.6f}초여야 합니다. 초, mm:ss 또는 hh:mm:ss를 사용하세요.",
        "跟踪时间须满足 0 <= 起点 < 终点 <= {duration:.6f} 秒。请输入秒、分:秒或时:分:秒。",
        "追蹤時間須滿足 0 <= 起點 < 終點 <= {duration:.6f} 秒。請輸入秒、分:秒或時:分:秒。"),
    "No manually edited frames in this interval; paint, erase or draw an anchor first": (
        "이 구간에 수동 편집 프레임이 없습니다. 먼저 칠하기, 지우기 또는 도형으로 기준을 만드세요.",
        "区间内没有手动编辑帧；请先涂抹、擦除或绘制修正参考帧。",
        "區間內沒有手動編輯影格；請先塗抹、擦除或繪製修正參考影格。"),
    "Tracking manual mask corrections": ("수동 마스크 수정 추적 중", "正在跟踪手动蒙版修正", "正在追蹤手動遮罩修正"),
    "Propagation cancelled; no masks were changed": ("추적 취소됨; 마스크는 변경되지 않았습니다", "已取消跟踪，蒙版未改变", "已取消追蹤，遮罩未變更"),
    "Tracked corrections on {frames} frames. Stopped at {stops} boundaries (cuts, manual anchors or uncertain motion). Review before saving; Undo is available.": (
        "{frames}개 프레임의 수정을 추적했습니다. 장면 전환, 수동 기준 또는 불확실한 움직임으로 {stops}곳에서 멈췄습니다. 저장 전에 검토하세요. 실행 취소가 가능합니다.",
        "已跟踪修正 {frames} 帧，在 {stops} 个边界停止（切镜、手动参考帧或不可靠运动）。请检查后保存，支持撤销。",
        "已追蹤修正 {frames} 格，在 {stops} 個邊界停止（切鏡、手動參考影格或不可靠運動）。請檢查後儲存，支援復原。"),
    "Cancelling propagation; wait for it to finish before closing": (
        "추적 취소 중입니다. 완료 후 창을 닫으세요", "正在取消跟踪，请等待结束后关闭窗口", "正在取消追蹤，請等候結束後關閉視窗"),
    "Tracked frame": ("추적 프레임", "跟踪帧", "追蹤影格"),
    "Scene cut": ("장면 전환", "切镜", "切鏡"),
    "Manual anchor": ("수동 기준", "手动参考帧", "手動參考影格"),
    "Uncertain motion": ("불확실한 움직임", "不可靠运动", "不可靠運動"),
    "Detection log: {path}": ("감지 로그: {path}", "检测日志：{path}", "偵測記錄：{path}"),
    "Reset masks in a time interval": ("시간 구간의 마스크 초기화", "按时间范围重置蒙版", "依時間範圍重設遮罩"),
    "Reset start (included)": ("초기화 시작 (포함)", "重置起点（包含）", "重設起點（包含）"),
    "Reset end (excluded)": ("초기화 끝 (제외)", "重置终点（不包含）", "重設終點（不包含）"),
    "Reset interval to original masks": ("이 구간을 원래 마스크로 초기화", "将指定范围恢复为原始蒙版", "將指定範圍還原為原始遮罩"),
    "Original-video times: seconds, mm:ss or hh:mm:ss. Only this reset uses these times; review and export periods stay unchanged.": (
        "원본 동영상의 시간을 초, mm:ss 또는 hh:mm:ss로 입력하세요. 이 시간은 초기화에만 사용되며 검토 및 내보내기 구간은 유지됩니다.",
        "输入原视频时间：秒、分:秒或时:分:秒。这些时间仅用于重置，不改变检查或导出的时段。",
        "輸入原影片時間：秒、分:秒或時:分:秒。這些時間僅用於重設，不會改變檢查或匯出的時段。"),
    "Reset times must satisfy 0 <= start < end <= {duration:.6f}s. Use seconds, mm:ss or hh:mm:ss.": (
        "0 <= 시작 < 끝 <= {duration:.6f}초여야 합니다. 초, mm:ss 또는 hh:mm:ss를 사용하세요.",
        "重置时间须满足 0 <= 起点 < 终点 <= {duration:.6f} 秒。请输入秒、分:秒或时:分:秒。",
        "重設時間須滿足 0 <= 起點 < 終點 <= {duration:.6f} 秒。請輸入秒、分:秒或時:分:秒。"),
    "Original masks restored from {start:.3f}s to {end:.3f}s (end excluded). Undo is available; Save keeps the reset.": (
        "{start:.3f}초부터 {end:.3f}초 전까지 원래 마스크로 복원했습니다. 실행 취소가 가능하며 저장하면 유지됩니다.",
        "已恢复 {start:.3f} 秒至 {end:.3f} 秒之前的原始蒙版。可以撤销；保存后保留重置结果。",
        "已還原 {start:.3f} 秒至 {end:.3f} 秒之前的原始遮罩。可以復原；儲存後保留重設結果。"),
    "Shape frame": ("도형 프레임", "形状帧", "形狀影格"),
    "Select / edit vertices (S)": ("선택 / 꼭짓점 편집 (S)", "选择 / 编辑顶点（S）", "選取 / 編輯頂點（S）"),
    "Move mask (M)": ("마스크 이동 (M)", "移动蒙版（M）", "移動遮罩（M）"),
    "S edits vertices; M moves the whole mask; T resizes with corner handles. K starts position/size animation. Animated edits add a key; otherwise only this frame changes. Esc cancels a drag.": (
        "S: 꼭짓점 편집, M: 전체 이동, T: 모서리로 크기 조절. K: 위치/크기 애니메이션. 애니메이션 편집은 키를 추가하며 그 외에는 현재 프레임만 바뀝니다. Esc로 드래그를 취소합니다.",
        "S 编辑顶点；M 移动整个蒙版；T 拖动角点缩放；K 开始位置 / 大小动画。动画编辑会新增关键帧，否则只修改当前帧。Esc 取消拖动。",
        "S 編輯頂點；M 移動整個遮罩；T 拖曳角點縮放；K 開始位置 / 大小動畫。動畫編輯會新增關鍵影格，否則只修改目前影格。Esc 取消拖曳。"),
    "Moved the mask on frame {frame}. Other frames and regions are kept. Undo is available; Save keeps the move.": (
        "프레임 {frame}의 마스크를 이동했습니다. 다른 프레임과 영역은 유지됩니다. 실행 취소가 가능하며 저장하면 유지됩니다.",
        "已移动第 {frame} 帧的蒙版，保留其他帧和区域。可以撤销，保存后保留移动结果。",
        "已移動第 {frame} 影格的遮罩，保留其他影格及區域。可以復原，儲存後保留移動結果。"),
    "Draw rectangle (R)": ("사각형 그리기 (R)", "绘制矩形（R）", "繪製矩形（R）"),
    "Carry edit forward (F)": ("편집을 다음 프레임에 적용 (F)", "将编辑沿用到下一帧（F）", "將編輯沿用至下一影格（F）"),
    "Carry the selected region forward. Unedited detections copy the full mask; ordinary brush edits carry only corrections. After navigating forward, apply here; otherwise advance one frame. Other regions are kept. No motion estimation.": (
        "선택 영역을 앞으로 전달합니다. 편집하지 않은 감지는 전체 마스크를, 일반 브러시 편집은 수정 부분만 복사합니다. 앞으로 이동한 뒤에는 현재 프레임에 적용하고, 아니면 한 프레임 진행합니다. 다른 영역은 유지되며 움직임은 추정하지 않습니다.",
        "向后续帧沿用所选区域。未编辑的检测复制完整蒙版；普通画笔编辑只沿用修正部分。若已前进则应用到当前帧，否则前进一帧。保留其他区域，不估计运动。",
        "向後續影格沿用所選區域。未編輯的偵測複製完整遮罩；一般畫筆編輯只沿用修正部分。若已前進則套用至目前影格，否則前進一影格。保留其他區域，不估計移動。"),
    "Select a region with a mask or correction before carrying forward": (
        "전달할 마스크나 수정이 있는 영역을 선택하세요", "请先选择有蒙版或修正的区域，再沿用到后续帧", "請先選取有遮罩或修正的區域，再沿用至後續影格"),
    "Correction from frame {source} applied to frame {frame}; automatic detections and other regions kept.": (
        "프레임 {source}의 수정을 프레임 {frame}에 적용했습니다. 자동 감지와 다른 영역은 유지됩니다.",
        "已将第 {source} 帧的修正应用到第 {frame} 帧，保留自动检测和其他区域。",
        "已將第 {source} 影格的修正套用至第 {frame} 影格，保留自動偵測及其他區域。"),
    "Choose the target in Selected object first, then Ctrl-click the later detector regions and click Link. Link only masks of the same physical object; missing frames remain empty.": (
        "먼저 선택 객체에서 대상을 선택하고, 나중의 감지 영역을 Ctrl-클릭한 뒤 연결하세요. 같은 실제 객체의 마스크만 연결하세요. 누락 프레임은 비어 있습니다.",
        "先在“所选对象”中选择目标对象，再按住 Ctrl 点击后续检测区域并点击关联。只关联同一个实际对象的蒙版，缺失帧保持空白。",
        "先在「所選物件」中選擇目標物件，再按住 Ctrl 點選後續偵測區域並點選關聯。只關聯同一個實際物件的遮罩，缺失影格保持空白。"),
    "A/D or arrows: frame · S/R: select/rectangle · M: move mask · B/E: paint/erase · C/V or [/]: brush size · F: carry edit · Shift+F: copy mask back · Ctrl+Z/Y: undo/redo · Space: play": (
        "A/D 또는 화살표: 프레임 · S/R: 선택/사각형 · M: 이동 · B/E: 칠하기/지우기 · C/V 또는 [/]: 크기 · F: 편집 전달 · Shift+F: 이전 프레임에 마스크 복사 · Ctrl+Z/Y: 실행 취소/다시 실행 · 스페이스: 재생",
        "A/D 或方向键：逐帧 · S/R：选择/矩形 · M：移动蒙版 · B/E：画笔/橡皮 · C/V 或 [/]：笔刷大小 · F：沿用编辑 · Shift+F：复制蒙版到上一帧 · Ctrl+Z/Y：撤销/重做 · 空格：播放",
        "A/D 或方向鍵：逐影格 · S/R：選取/矩形 · M：移動遮罩 · B/E：畫筆/橡皮 · C/V 或 [/]：筆刷大小 · F：沿用編輯 · Shift+F：複製遮罩至上一影格 · Ctrl+Z/Y：復原/重做 · 空白鍵：播放"),
    "Carry mask backward (Shift+F)": ("이전 프레임에 마스크 복사 (Shift+F)", "复制蒙版到上一帧（Shift+F）", "複製遮罩至上一影格（Shift+F）"),
    "Copy the selected mask backward. After navigating to an earlier frame, apply the last visible selected mask here; otherwise step back one frame. Other regions are kept. No motion estimation; Undo is available.": (
        "선택 마스크를 이전으로 복사합니다. 앞 프레임으로 이동한 뒤에는 마지막으로 보인 선택 마스크를 현재 프레임에 적용하고, 아니면 한 프레임 뒤로 이동합니다. 다른 영역은 유지됩니다. 움직임을 추정하지 않으며 실행 취소할 수 있습니다.",
        "向前一帧复制所选蒙版。若已切换到更早的帧，则将上次可见的所选蒙版应用到当前帧；否则后退一帧。保留其他区域。不估计运动，支持撤销。",
        "向前一影格複製所選遮罩。若已切換至較早的影格，則將上次可見的所選遮罩套用至目前影格；否則後退一影格。保留其他區域。不估計移動，支援復原。"),
    "Already at the first frame of this review period": ("이미 검토 구간의 첫 프레임입니다", "已到达当前检查时段的第一帧", "已到達目前檢查時段的第一影格"),
    "Select a region with a mask on this frame before copying backward": ("이 프레임에 마스크가 있는 영역을 먼저 선택하세요", "请先选择在当前帧有蒙版的区域，再向前一帧复制", "請先選取目前影格有遮罩的區域，再複製至前一影格"),
    "Mask from frame {source} copied to frame {frame}. Adjust for motion; Undo is available.": (
        "프레임 {source}의 마스크를 프레임 {frame}에 복사했습니다. 움직임에 맞춰 조정하세요. 실행 취소할 수 있습니다.",
        "已将第 {source} 帧的蒙版复制到第 {frame} 帧。请按运动调整，支持撤销。",
        "已將第 {source} 影格的遮罩複製至第 {frame} 影格。請依移動調整，支援復原。"),
    "Paint, erase or draw a component before carrying it forward": (
        "먼저 칠하거나 지우거나 도형을 그리세요", "请先涂抹、擦除或绘制一个组件，再沿用编辑", "請先塗抹、擦除或繪製一個元件，再沿用編輯"),
    "Manual edit carried to frame {frame}; automatic detections kept.": (
        "수동 편집을 프레임 {frame}에 적용했습니다. 자동 감지는 유지됩니다.",
        "已将手动编辑沿用到第 {frame} 帧，保留了自动检测。", "已將手動編輯沿用至第 {frame} 影格，保留了自動偵測。"),
    "Rerun detection: this frame": ("이 프레임만 다시 감지", "重新检测当前帧", "重新偵測目前影格"),
    "Run the detector on this frame only and replace its mask edits. Other frames are kept. Undo is available.": (
        "이 프레임만 감지해 마스크 편집을 교체합니다. 다른 프레임은 유지되며 실행 취소할 수 있습니다.",
        "只检测当前帧并替换该帧的蒙版编辑，保留其他帧；可以撤销。", "只偵測目前影格並替換該影格的遮罩編輯，保留其他影格；可以復原。"),
    "Reset this period to original masks": ("이 구간을 원래 마스크로 초기화", "将当前时段恢复为原始蒙版", "將目前時段還原為原始遮罩"),
    "Restore original detections for this period. Older projects without stored originals restore the masks as opened. Undo is available.": (
        "이 구간의 원래 감지 결과를 복원합니다. 원본을 저장하지 않은 이전 프로젝트는 열었을 때 상태로 복원하며 실행 취소할 수 있습니다.",
        "恢复当前时段的原始检测结果。未保存原始结果的旧项目恢复到打开时的状态；可以撤销。",
        "還原目前時段的原始偵測結果。未儲存原始結果的舊專案還原為開啟時的狀態；可以復原。"),
    "Original masks restored for this period. Older projects use their opened state. Undo can bring back your edits.": (
        "이 구간을 원래 마스크로 복원했습니다. 이전 프로젝트는 열었을 때 상태를 사용합니다. 실행 취소로 편집을 되돌릴 수 있습니다.",
        "已恢复当前时段的原始蒙版（旧项目使用打开时的状态），可撤销以找回编辑。",
        "已還原目前時段的原始遮罩（舊專案使用開啟時的狀態），可復原以找回編輯。"),
    "Merge selected regions (this period)": ("선택 영역 합치기 (이 구간)", "合并选中区域（当前时段）", "合併選取區域（目前時段）"),
    "Ctrl-click or Shift-click enabled regions, then merge their mask shapes into one region for this review period. The enclosing rectangle is not filled.": (
        "Ctrl/Shift 클릭으로 활성 영역들을 선택해 이 구간의 마스크를 하나로 합칩니다. 바깥 사각형 전체를 채우지 않습니다.",
        "按 Ctrl 或 Shift 点击已启用的区域，将当前检查时段内的蒙版形状合并为一个区域，不会填满外接矩形。",
        "按 Ctrl 或 Shift 點選已啟用區域，將目前檢查時段內的遮罩形狀合併為一個區域，不會填滿外接矩形。"),
    "Overlapping enabled masks: merge regions that belong together.": (
        "활성 마스크가 겹칩니다. 같은 대상의 영역들을 합치세요.", "已启用蒙版重叠：可合并属于同一对象的区域。", "已啟用遮罩重疊：可合併屬於同一物件的區域。"),
    "Merging masks; source video is unchanged": ("마스크 합치는 중; 원본 동영상은 유지됩니다", "正在合并蒙版，不修改原视频", "正在合併遮罩，不修改原影片"),
    "Merged shapes into one region. Only the mask is restored, not the entire rectangle.": (
        "마스크들을 하나의 영역으로 합쳤습니다. 사각형 전체가 아닌 마스크만 복원합니다.",
        "已将形状合并为一个区域，仅修复蒙版，不会修复整个矩形。", "已將形狀合併為一個區域，僅修復遮罩，不會修復整個矩形。"),
    "Select at least two regions with Ctrl-click or Shift-click": (
        "Ctrl/Shift 클릭으로 두 개 이상의 영역을 선택하세요", "请按 Ctrl 或 Shift 点击选择至少两个区域", "請按 Ctrl 或 Shift 點選至少兩個區域"),
    "Only enabled regions can be merged. Check the intended regions first.": (
        "활성 영역만 합칠 수 있습니다. 먼저 대상 영역을 체크하세요.", "只能合并已启用区域，请先勾选需要合并的区域。", "只能合併已啟用區域，請先勾選需要合併的區域。"),
    "Selected regions have no masks in this review period": (
        "선택한 영역에는 이 구간의 마스크가 없습니다", "选中区域在当前检查时段内没有蒙版", "選取區域在目前檢查時段內沒有遮罩"),
    "Merge cancelled; no masks were changed": ("합치기 취소됨; 마스크는 변경되지 않았습니다", "已取消合并，蒙版未更改", "已取消合併，遮罩未變更"),
    "Green: enabled; red: excluded. Color shows the mask, boxes show region bounds. Only checked regions are restored, with a soft edge. Brush edits one region on this frame. Polygon keyframes move its shape between frames. Ctrl/Shift-click selects regions to merge.": (
        "녹색은 활성, 빨간색은 제외입니다. 색은 마스크이고 상자는 영역 경계입니다. 체크한 영역만 부드러운 경계로 복원합니다. 브러시는 이 프레임의 한 영역을 편집하고 다각형 키프레임은 움직임을 보간합니다. Ctrl/Shift 클릭으로 합칠 영역들을 선택합니다.",
        "绿色为启用，红色为排除。颜色表示蒙版，方框表示区域边界。仅修复勾选区域，并柔化边缘。笔刷只修改当前帧的一个区域，多边形关键帧用于插值移动形状。按 Ctrl/Shift 点击可多选并合并区域。",
        "綠色為啟用，紅色為排除。顏色表示遮罩，方框表示區域邊界。僅修復勾選區域，並柔化邊緣。筆刷只修改目前影格的一個區域，多邊形關鍵影格用於內插移動形狀。按 Ctrl/Shift 點選可多選並合併區域。"),
    "Review period: {start:.2f}–{end:.2f}s. Frame numbers refer to the original video.": (
        "검토 구간: {start:.2f}–{end:.2f}초. 프레임 번호는 원본 동영상 기준입니다.",
        "检查时段：{start:.2f}–{end:.2f} 秒。帧编号以原视频为准。",
        "檢查時段：{start:.2f}–{end:.2f} 秒。影格編號以原影片為準。"),
    "Section {elapsed:.2f}s / {length:.2f}s · Source {source:.2f}s": (
        "구간 {elapsed:.2f} / {length:.2f}초 · 원본 {source:.2f}초",
        "片段 {elapsed:.2f} / {length:.2f} 秒 · 原视频 {source:.2f} 秒",
        "片段 {elapsed:.2f} / {length:.2f} 秒 · 原影片 {source:.2f} 秒"),
    "Paint mask (B)": ("마스크 칠하기 (B)", "画笔（B）", "畫筆（B）"),
    "Erase mask (E)": ("마스크 지우기 (E)", "橡皮（E）", "橡皮（E）"),
    "Brush diameter": ("브러시 지름", "画笔直径", "畫筆直徑"),
    "Painted frame": ("칠한 프레임", "涂抹帧", "塗抹影格"),
    "Previous frame: Left or A": ("이전 프레임: 왼쪽 화살표 또는 A", "上一帧：左箭头或 A", "上一影格：左箭頭或 A"),
    "Next frame: Right or D": ("다음 프레임: 오른쪽 화살표 또는 D", "下一帧：右箭头或 D", "下一影格：右箭頭或 D"),
    "Brush diameter in source pixels. Right-click opens the object menu; Alt+right-click temporarily erases. With animation, painting adds a motion key.": (
        "원본 픽셀 단위 지름입니다. 우클릭은 물체 메뉴를 열고 Alt+우클릭은 임시 지우기입니다. 애니메이션에서 칠하면 모션 키가 추가됩니다.",
        "直径以原视频像素为单位。右键打开对象菜单；Alt+右键可临时擦除。动画启用时，涂抹会新增运动关键帧。",
        "直徑以原影片像素為單位。右鍵開啟物件選單；Alt+右鍵可暫時擦除。動畫啟用時，塗抹會新增移動關鍵影格。"),
    "Left/Right or A/D: frame · Space: play/pause · B/E: paint/erase · [/]: brush size · Ctrl+Z/Y: undo/redo": (
        "왼쪽/오른쪽 또는 A/D: 프레임 · 스페이스: 재생/정지 · B/E: 칠하기/지우기 · [/]: 크기 · Ctrl+Z/Y: 실행 취소/다시 실행",
        "←/→ 或 A/D：逐帧 · 空格：播放/暂停 · B/E：画笔/橡皮 · [/]：笔刷大小 · Ctrl+Z/Y：撤销/重做",
        "←/→ 或 A/D：逐影格 · 空白鍵：播放/暫停 · B/E：畫筆/橡皮 · [/]：筆刷大小 · Ctrl+Z/Y：復原/重做"),
    "Brush edits affect only the current frame. Other frames keep their original segmentation; polygon keyframes still interpolate motion.": (
        "브러시 편집은 현재 프레임에만 적용됩니다. 다른 프레임의 원래 분할 마스크는 유지되고 다각형 키프레임의 움직임은 계속 보간됩니다.",
        "笔刷编辑仅作用于当前帧，其他帧保留原始分割蒙版；多边形关键帧仍按运动插值。",
        "筆刷編輯僅作用於目前影格，其他影格保留原始分割遮罩；多邊形關鍵影格仍按運動內插。"),
    "Review masks": ("마스크 검토", "检查蒙版", "檢查遮罩"),
    "Review and edit masks": ("마스크 검토 및 편집", "检查和编辑蒙版", "檢查和編輯遮罩"),
    "Reviewed masks": ("검토한 마스크", "已检查的蒙版", "已檢查的遮罩"),
    "Run detection only": ("감지만 실행", "仅运行检测", "僅執行偵測"),
    "Cancel detection": ("감지 취소", "取消检测", "取消偵測"),
    "Show masks": ("마스크 표시", "显示蒙版", "顯示遮罩"),
    "Play / pause": ("재생 / 일시 정지", "播放 / 暂停", "播放 / 暫停"),
    "Add region": ("영역 추가", "添加区域", "新增區域"),
    "Select / edit vertices": ("선택 / 꼭짓점 편집", "选择 / 编辑顶点", "選取 / 編輯頂點"),
    "Draw rectangle": ("사각형 그리기", "绘制矩形", "繪製矩形"),
    "Draw polygon (right-click to finish)": ("다각형 그리기 (우클릭으로 완료)", "绘制多边形（右键完成）", "繪製多邊形（右鍵完成）"),
    "Start frame": ("시작 프레임", "起始帧", "起始影格"),
    "End frame": ("마지막 프레임", "结束帧", "結束影格"),
    "Mask keyframes": ("마스크 키프레임", "蒙版关键帧", "遮罩關鍵影格"),
    "Delete keyframe": ("키프레임 삭제", "删除关键帧", "刪除關鍵影格"),
    "Delete region": ("영역 삭제", "删除区域", "刪除區域"),
    "Open mask project": ("마스크 프로젝트 열기", "打开蒙版项目", "開啟遮罩專案"),
    "Undo": ("실행 취소", "撤销", "復原"),
    "Redo": ("다시 실행", "重做", "重做"),
    "Mosaic": ("모자이크", "马赛克", "馬賽克"),
    "Face detection": ("얼굴 감지", "人脸检测", "人臉偵測"),
    "Manual mask": ("수동 마스크", "手动蒙版", "手動遮罩"),
    "Could not decode this frame": ("이 프레임을 읽을 수 없습니다", "无法解码此帧", "無法解碼此影格"),
    "Discard unsaved mask edits?": ("저장하지 않은 마스크 편집을 버릴까요?", "放弃未保存的蒙版编辑？", "放棄未儲存的遮罩編輯？"),
    "Select one video to review its masks": ("마스크를 검토할 동영상 하나를 선택하세요", "请选择一个视频以检查蒙版", "請選擇一個影片以檢查遮罩"),
    "The current restoration keeps running. Review this video after it finishes.": (
        "현재 복원은 계속 진행됩니다. 완료 후 이 동영상을 검토하세요.", "当前修复仍在运行，请完成后再检查此视频。", "目前修復仍在執行，請完成後再檢查此影片。"),
    "Mask projects currently support flat video; set VR video to No.": (
        "마스크 프로젝트는 일반 동영상만 지원합니다. VR을 꺼 주세요.", "蒙版项目目前支持普通视频，请将 VR 设置为否。", "遮罩專案目前支援一般影片，請將 VR 設為否。"),
    "Reviewed masks use region restoration. Turn off whole-picture mode and VR.": (
        "검토한 마스크는 영역 복원을 사용합니다. 전체 화면 모드와 VR을 꺼 주세요.", "已检查的蒙版使用区域修复，请关闭全画面模式和 VR。", "已檢查的遮罩使用區域修復，請關閉全畫面模式和 VR。"),
    "Wait for the current restoration to finish before starting GPU detection.": (
        "현재 복원이 끝난 뒤 GPU 감지를 시작하세요.", "请等待当前修复完成后再启动 GPU 检测。", "請等待目前修復完成後再啟動 GPU 偵測。"),
    "Loading detector; restoration models are not loaded": (
        "감지 모델을 불러오는 중; 복원 모델은 불러오지 않습니다", "正在加载检测器，不加载修复模型", "正在載入偵測器，不載入修復模型"),
    "Detection complete. Review checked regions before saving.": (
        "감지가 완료되었습니다. 선택한 영역을 검토한 뒤 저장하세요.", "检测完成，请检查勾选区域后保存。", "偵測完成，請檢查勾選區域後儲存。"),
    "Detection was cancelled or failed": ("감지가 취소되었거나 실패했습니다", "检测已取消或失败", "偵測已取消或失敗"),
    "Green: enabled. Red: excluded, including face detections. Only checked regions are restored. Draw at two frames to interpolate motion; adjust the start/end frame range. Editing a detection's box replaces its mask with your polygon. Frame numbers start at 0.": (
        "녹색은 선택, 빨간색은 얼굴 등을 제외한 영역입니다. 체크한 영역만 복원합니다. 두 프레임에 마스크를 그리면 움직임을 보간합니다. 시작/마지막 프레임을 조정하세요. 감지 상자를 편집하면 다각형으로 바뀝니다. 프레임 번호는 0부터입니다.",
        "绿色为启用，红色为排除（包括人脸检测）。仅修复勾选区域。在两个帧上绘制可插值移动轨迹，并调整起止帧。编辑检测框会将其蒙版替换为您绘制的多边形。帧编号从 0 开始。",
        "綠色為啟用，紅色為排除（包括人臉偵測）。僅修復勾選區域。在兩個影格上繪製可內插移動軌跡，並調整起止影格。編輯偵測框會將其遮罩替換為您繪製的多邊形。影格編號從 0 開始。"),
    "Whole-picture mode: the initial check and LTX compilation are off; detection settings do not apply.": (
        "전체 화면 모드에서는 첫 검사와 LTX 컴파일이 꺼지며 감지 설정은 적용되지 않습니다.",
        "全画面模式：初始检查和 LTX 编译已关闭，检测设置不生效。",
        "全畫面模式：初始檢查和 LTX 編譯已關閉，偵測設定不生效。",
    ),
    "Skip initial mosaic check (still uses automatic detection)": (
        "첫 모자이크 검사 건너뛰기 (자동 감지는 계속 사용)",
        "跳过初始马赛克检查（仍使用自动检测）",
        "略過初始馬賽克檢查（仍使用自動偵測）",
    ),
    "Only bypasses the initial input check. Does not force restoration or enable whole-picture mode; automatic detection and face exclusion still apply.": (
        "입력의 첫 검사만 건너뜁니다. 강제 복원이나 전체 화면 복원을 켜지 않습니다. 자동 감지와 얼굴 제외는 계속 적용됩니다.",
        "仅跳过输入视频的初始检查，不会强制修复，也不会开启全画面模式；仍依赖自动检测，并排除人脸区域。",
        "僅略過輸入影片的初始檢查，不會強制修復，也不會開啟全畫面模式；仍依賴自動偵測，並排除人臉區域。",
    ),
    "Restore whole picture (kiyo-ltx; redraws everything)": (
        "전체 화면 복원 (kiyo-ltx; 모든 영역을 다시 그림)",
        "全画面修复（kiyo-ltx；重绘所有区域）",
        "全畫面修復（kiyo-ltx；重繪所有區域）",
    ),
    "Use for synthetic test mosaics or when automatic detection misses the mosaic. Redraws the entire picture, including faces and areas without a mosaic. Requires kiyo-ltx and flat video. Detection settings do not apply.": (
        "합성 테스트 모자이크나 자동 감지가 놓치는 모자이크에 사용합니다. 얼굴과 모자이크가 없는 영역도 다시 그립니다. kiyo-ltx와 일반 동영상이 필요하며 감지 설정은 적용되지 않습니다.",
        "适用于合成测试马赛克或自动检测遗漏的情况。会重绘整个画面，包括人脸和没有马赛克的区域。需要 kiyo-ltx 和非 VR 视频。检测设置不生效。",
        "適用於合成測試馬賽克或自動偵測遺漏的情況。會重繪整個畫面，包括人臉和沒有馬賽克的區域。需要 kiyo-ltx 和非 VR 影片。偵測設定不生效。",
    ),
    "Compile LTX (longer preparation, faster processing)": (
        "LTX 컴파일 (준비는 더 오래, 처리는 더 빠르게)",
        "编译 LTX（准备较慢，处理更快）",
        "編譯 LTX（準備較慢，處理更快）",
    ),
    "Leave off for short tests: skips compilation and blank-clip warmup. Enable for longer automatic restores to improve processing speed. Model weights still need to load on every run. Whole-picture mode skips compilation.": (
        "짧은 테스트에서는 꺼 두면 컴파일과 빈 클립 예열을 건너뜁니다. 긴 자동 복원에서는 켜면 처리가 빨라집니다. 모델은 실행할 때마다 불러와야 하며 전체 화면 모드는 컴파일을 건너뜁니다.",
        "短片测试时保持关闭，可跳过编译和空白片段预热。较长的自动修复可开启以提高处理速度。每次运行仍需加载模型权重。全画面模式会跳过编译。",
        "短片測試時保持關閉，可略過編譯和空白片段預熱。較長的自動修復可開啟以提高處理速度。每次執行仍需載入模型權重。全畫面模式會略過編譯。",
    ),
    "Loading LTX weights for whole-picture restoration": (
        "전체 화면 복원용 LTX 모델 불러오는 중", "正在加载全画面修复所需的 LTX 权重", "正在載入全畫面修復所需的 LTX 權重"),
    "Loading detector and restoration models": (
        "감지 및 복원 모델 불러오는 중", "正在加载检测和修复模型", "正在載入偵測和修復模型"),
    "Preparing kiyo GPU engines (the first run builds them)": (
        "kiyo GPU 엔진 준비 중 (첫 실행 시 생성)", "正在准备 kiyo GPU 引擎（首次运行会构建引擎）", "正在準備 kiyo GPU 引擎（首次執行會建置引擎）"),
    "Compiling and warming LTX (the first run can take several minutes)": (
        "LTX 컴파일 및 예열 중 (첫 실행은 몇 분 걸릴 수 있음)", "正在编译和预热 LTX（首次运行可能需要数分钟）", "正在編譯和預熱 LTX（首次執行可能需要數分鐘）"),
    "Fill detection gaps (frames)": ("감지 누락 채우기 (프레임)", "填补检测间隙（帧）", "填補偵測間隙（影格）"),
    "Minimum track length (frames)": ("최소 추적 길이 (프레임)", "最短追踪长度（帧）", "最短追蹤長度（影格）"),
    "Extra mask expansion (pixels)": ("추가 마스크 확장 (픽셀)", "额外蒙版扩展（像素）", "額外遮罩擴展（像素）"),
    "Add videos": ("동영상 추가", "添加视频", "新增影片"),
    "Add folder": ("폴더 추가", "添加文件夹", "新增資料夾"),
    "Remove": ("제거", "移除", "移除"),
    "Move up": ("위로 이동", "上移", "上移"),
    "Move down": ("아래로 이동", "下移", "下移"),
    "Advanced": ("고급", "高级", "進階"),
    "Before/after previews": ("전후 비교 미리보기", "前后对比预览", "前後對比預覽"),
    "Video format": ("비디오 형식", "视频格式", "影片格式"),
    "Output quality": ("출력 품질", "输出质量", "輸出品質"),
    "Same as the source": ("원본과 같게", "与原视频相同", "與原影片相同"),
    "Smaller files (a little softer)": ("더 작은 파일 (약간 부드러움)", "更小的文件（画质略低）", "更小的檔案（畫質略低）"),
    "Higher (bigger files)": ("더 높게 (더 큰 파일)", "更高（文件更大）", "更高（檔案更大）"),
    "GPU": ("GPU", "GPU", "GPU"),
    "All GPUs (each video split across them)": (
        "모든 GPU (각 동영상을 나누어 처리)",
        "所有 GPU（每个视频分到各 GPU 处理）",
        "所有 GPU（每部影片分到各 GPU 處理）",
    ),
    "H.264 (plays everywhere)": ("H.264 (어디서나 재생)", "H.264（到处都能播放）", "H.264（到處都能播放）"),
    "HEVC (smaller files, needs a newer player)": (
        "HEVC (더 작은 파일, 최신 플레이어 필요)",
        "HEVC（文件更小，需要较新的播放器）",
        "HEVC（檔案更小，需要較新的播放器）",
    ),
    "Also write up to 3 short side-by-side clips (with a kukkiri watermark) of the most restored moments, next to "
    "each restored video": (
        "복원된 동영상 옆에, 가장 많이 복원된 장면의 짧은 비교 클립(kukkiri 워터마크 포함)을 최대 3개까지 함께 저장합니다",
        "在每个修复后的视频旁，另存最多 3 段修复最多片段的并排对比短片（带 kukkiri 水印）",
        "在每部修復後的影片旁，另存最多 3 段修復最多片段的並排對比短片（含 kukkiri 浮水印）",
    ),
    "Start": ("시작", "开始", "開始"),
    "Stop": ("중지", "停止", "停止"),
    "Pause": ("일시정지", "暂停", "暫停"),
    "Resume": ("계속", "继续", "繼續"),
    "Paused": ("일시정지됨", "已暂停", "已暫停"),
    "Paused.": ("일시정지됨.", "已暂停。", "已暫停。"),
    "Restoring.": ("복원 중.", "正在修复。", "正在修復。"),
    "Pause the restore to use the PC for something else. Resume carries on where it stopped.": (
        "다른 작업에 PC를 쓰려면 복원을 일시정지하세요. 계속을 누르면 멈춘 곳에서 이어갑니다.",
        "暂停修复以便用电脑做别的事。点继续会从停下的地方接着做。",
        "暫停修復以便用電腦做別的事。點繼續會從停下的地方接著做。"),
    "Log": ("로그", "日志", "記錄"),
    "System check": ("시스템 점검", "系统检查", "系統檢查"),
    "Language": ("언어", "语言", "語言"),
    "Browse": ("찾아보기", "浏览", "瀏覽"),
    "Choose folder": ("폴더 선택", "选择文件夹", "選擇資料夾"),
    "Add videos": ("동영상 추가", "添加视频", "新增影片"),
    "Videos": ("동영상", "视频", "影片"),
    "Add a folder of videos": ("동영상 폴더 추가", "添加视频文件夹", "新增影片資料夾"),
    "Model": ("모델", "模型", "模型"),
    "Weights folder": ("모델 파일 폴더", "模型文件夹", "模型資料夾"),
    "Output folder": ("출력 폴더", "输出文件夹", "輸出資料夾"),
    "next to each input": ("각 원본 파일 옆", "与原视频相同位置", "與原影片相同位置"),
    "latest": ("최신", "最新", "最新"),
    "best quality, needs an 8 GB GPU": ("최고 품질, 8 GB GPU 필요", "画质最佳，需要 8 GB 显存的 GPU", "畫質最佳，需要 8 GB 顯示記憶體的 GPU"),
    "Keep 60 fps videos at their full frame rate (kiyo-ltx, about twice as slow)": (
        "60fps 동영상을 원래 프레임 속도로 유지 (kiyo-ltx, 약 2배 느림)",
        "60 fps 视频保持原帧率（kiyo-ltx，约慢一倍）",
        "60 fps 影片保持原影格率（kiyo-ltx，約慢一倍）",
    ),
    "Low RAM mode (kiyo-ltx: for PCs with 32 GB of RAM or less, somewhat slower)": (
        "저RAM 모드 (kiyo-ltx: RAM 32 GB 이하 PC용, 약간 느림)",
        "低内存模式（kiyo-ltx：适用于内存 32 GB 或更少的电脑，稍慢）",
        "低記憶體模式（kiyo-ltx：適用於記憶體 32 GB 或更少的電腦，稍慢）",
    ),
    "kiyo-ltx on GPUs under 32 GB keeps about 12 GB of the model locked in RAM. With little RAM free, that can slow the whole PC down until the restore stalls. Low RAM mode locks only what fits and leaves the rest movable: safer, but LTX runs somewhat slower. Turn it on if restores slow down or stop on this PC.": (
        "GPU 메모리가 32 GB 미만이면 kiyo-ltx는 모델 약 12 GB를 RAM에 고정합니다. 여유 RAM이 적으면 PC 전체가 느려져 복원이 멈출 수 있습니다. 저RAM 모드는 들어가는 만큼만 고정하고 나머지는 이동 가능하게 둡니다. 더 안전하지만 LTX가 약간 느려집니다. 이 PC에서 복원이 느려지거나 멈추면 켜세요.",
        "GPU 显存低于 32 GB 时，kiyo-ltx 会把约 12 GB 的模型锁定在内存中。可用内存不足时，整台电脑会变慢，直到复原停滞。低内存模式只锁定放得下的部分，其余可被移动：更稳妥，但 LTX 会稍慢。如果在这台电脑上复原变慢或停止，请开启。",
        "GPU 顯示記憶體低於 32 GB 時，kiyo-ltx 會把約 12 GB 的模型鎖定在記憶體中。可用記憶體不足時，整台電腦會變慢，直到復原停滯。低記憶體模式只鎖定放得下的部分，其餘可被移動：更穩妥，但 LTX 會稍慢。如果在這台電腦上復原變慢或停止，請開啟。",
    ),
    "Detection sensitivity": ("감지 민감도", "检测灵敏度", "偵測靈敏度"),
    "VR video": ("VR 영상", "VR 视频", "VR 影片"),
    "No (flat video)": ("아니요 (일반 영상)", "否（普通视频）", "否（一般影片）"),
    "Side-by-side 180°": ("좌우 분할 180°", "左右并排 180°", "左右並排 180°"),
    "Side-by-side 180°, fisheye mosaic (blocks bend into fans near the bottom)": (
        "좌우 분할 180°, 어안 모자이크 (아래쪽에서 블록이 부채꼴로 휘어짐)",
        "左右并排 180°，鱼眼马赛克（底部的色块弯成扇形）",
        "左右並排 180°，魚眼馬賽克（底部的色塊彎成扇形）",
    ),
    "Normal": ("보통", "普通", "普通"),
    "High (also finds faint or small mosaics)": (
        "높음 (흐리거나 작은 모자이크도 감지)", "高（也能检测模糊或细小的马赛克）", "高（也能偵測模糊或細小的馬賽克）"),
    "Low (fewer false detections)": ("낮음 (오감지 감소)", "低（减少误检）", "低（減少誤判）"),
    "Limit to 1080p (faster for 4K videos)": ("1080p로 제한 (4K 동영상이 더 빨라짐)", "限制为 1080p（4K 视频更快）",
                                              "限制為 1080p（4K 影片更快）"),
    "Restore even if a video looks uncensored": ("무수정으로 보이는 동영상도 복원", "即使视频看起来没有打码也进行修复",
                                                 "即使影片看起來沒有打碼也進行修復"),
    "File": ("파일", "文件", "檔案"),
    "Section": ("구간", "片段", "片段"),
    "Status": ("상태", "状态", "狀態"),
    "Progress": ("진행률", "进度", "進度"),
    "Speed": ("속도", "速度", "速度"),
    "Time left": ("남은 시간", "剩余时间", "剩餘時間"),
    "{n} min": ("{n}분", "{n} 分钟", "{n} 分鐘"),
    "Resource use": ("리소스 사용", "资源占用", "資源占用"),
    "Still being tested. If kukkiri runs out of memory, set these back to their defaults.": (
        "아직 테스트 중입니다. kukkiri의 메모리가 부족해지면 이 설정을 기본값으로 되돌리세요.",
        "仍在测试中。如果 kukkiri 内存不足，请将这些设置恢复为默认值。",
        "仍在測試中。如果 kukkiri 記憶體不足，請將這些設定恢復為預設值。",
    ),
    "Limits on": ("제한 사용 중", "已启用限制", "已啟用限制"),
    "Set under Advanced, Resource use": ("고급 > 리소스 사용에서 설정", "在“高级 > 资源占用”中设置", "在「進階 > 資源占用」中設定"),
    "GPU memory": ("GPU 메모리", "显存", "顯示記憶體"),
    "RAM": ("RAM", "内存", "記憶體"),
    "GPU time": ("GPU 사용 시간", "GPU 时间", "GPU 時間"),
    "All (default)": ("전체 (기본값)", "全部（默认）", "全部（預設）"),
    "100% (default)": ("100% (기본값)", "100%（默认）", "100%（預設）"),
    "The most graphics memory kukkiri aims to use. Lower it to leave room for games or other apps. kiyo-ltx needs at least 8 GB and gets slower with less.": (
        "kukkiri가 사용할 수 있는 최대 그래픽 메모리입니다. 게임이나 다른 앱을 위해 여유를 두려면 낮추세요. kiyo-ltx는 최소 8 GB가 필요하며, 적을수록 느려집니다.",
        "kukkiri 最多可使用的显存。调低可为游戏或其他应用留出空间。kiyo-ltx 至少需要 8 GB，越少越慢。",
        "kukkiri 最多可使用的顯示記憶體。調低可為遊戲或其他應用程式留出空間。kiyo-ltx 至少需要 8 GB，越少越慢。"),
    "The most system memory kukkiri aims to use. Lower it if your PC slows down while restoring. Below 32 GB, kiyo-ltx gets slower.": (
        "kukkiri가 사용하려는 최대 시스템 메모리입니다. 복원 중 PC가 느려지면 낮추세요. 32 GB 미만에서는 kiyo-ltx가 느려집니다.",
        "kukkiri 力求不超过的系统内存。修复时电脑变慢请调低。低于 32 GB 时 kiyo-ltx 会变慢。",
        "kukkiri 力求不超過的系統記憶體。修復時電腦變慢請調低。低於 32 GB 時 kiyo-ltx 會變慢。"),
    "How much of the graphics card's time kukkiri takes. At 50%, it pauses as long as it works, so games and other apps stay smooth. Restoring takes longer.": (
        "kukkiri가 그래픽 카드 시간을 얼마나 쓰는지 정합니다. 50%이면 작업한 만큼 쉬어서 게임과 다른 앱이 부드럽게 돌아갑니다. 복원은 더 오래 걸립니다.",
        "kukkiri 占用显卡时间的比例。设为 50% 时，它工作多久就暂停多久，游戏和其他应用保持流畅。修复耗时更长。",
        "kukkiri 佔用顯示卡時間的比例。設為 50% 時，它工作多久就暫停多久，遊戲和其他應用程式保持流暢。修復耗時更長。"),
    "{n} min (this pass)": ("{n}분 (이번 단계)", "{n} 分钟（本阶段）", "{n} 分鐘（本階段）"),
    "whole video": ("전체 동영상", "整个视频", "整部影片"),
    "from {start}": ("{start}부터", "从 {start} 开始", "從 {start} 開始"),
    "Restore only part of this video": ("이 동영상의 일부만 복원", "只修复此视频的一部分", "只修復此影片的一部分"),
    "Duration": ("길이", "时长", "時長"),
    "from the beginning (e.g. 37:45)": ("처음부터 (예: 37:45)", "从头开始（例如 37:45）", "從頭開始（例如 37:45）"),
    "to the end (e.g. 0:30 for 30 seconds)": ("끝까지 (예: 0:30 = 30초)", "到结尾（例如 0:30 = 30 秒）", "到結尾（例如 0:30 = 30 秒）"),
    "Whole video": ("전체 동영상", "整个视频", "整部影片"),
    "OK": ("확인", "确定", "確定"),
    "Cancel": ("취소", "取消", "取消"),
    "Times are seconds, mm:ss or hh:mm:ss.": (
        "시간은 초, mm:ss 또는 hh:mm:ss 형식으로 입력하세요.",
        "时间格式为秒数、mm:ss 或 hh:mm:ss。",
        "時間格式為秒數、mm:ss 或 hh:mm:ss。",
    ),
    "Waiting": ("대기 중", "等待中", "等待中"),
    "Starting": ("시작 중", "正在启动", "正在啟動"),
    "Restoring": ("복원 중", "正在修复", "正在修復"),
    "Finishing": ("마무리 중", "正在完成", "正在完成"),
    "Preparing": ("준비 중", "正在准备", "正在準備"),
    "Downloading weights": ("모델 다운로드 중", "正在下载模型", "正在下載模型"),
    "Finding mosaics": ("모자이크 찾는 중", "正在查找马赛克", "正在尋找馬賽克"),
    "Restoring with LTX": ("LTX로 복원 중", "正在用 LTX 修复", "正在用 LTX 修復"),
    "Save log": ("로그 저장", "保存日志", "儲存日誌"),
    "Log saved to {path}": ("로그를 {path}에 저장했습니다", "日志已保存到 {path}", "日誌已儲存到 {path}"),
    "Support": ("지원", "支持", "支援"),
    "Discord (unofficial)": ("Discord (비공식)", "Discord（非官方）", "Discord（非官方）"),
    "Discord {n} (unofficial)": ("Discord {n} (비공식)", "Discord {n}（非官方）", "Discord {n}（非官方）"),
    "kukkiri {latest} is available (this is {installed}).": (
        "kukkiri {latest} 버전을 사용할 수 있습니다 (현재 {installed}).",
        "kukkiri {latest} 已发布（当前为 {installed}）。",
        "kukkiri {latest} 已發布（目前為 {installed}）。",
    ),
    "Open release page": ("릴리스 페이지 열기", "打开发布页面", "開啟發布頁面"),
    "Later": ("나중에", "稍后", "稍後"),
    "Update": ("업데이트", "更新", "更新"),
    "Or download the full installer (3.2 GB)": ("또는 전체 설치 프로그램 다운로드 (3.2GB)", "或下载完整安装程序（3.2 GB）", "或下載完整安裝程式（3.2 GB）"),
    "Download the full installer": ("전체 설치 프로그램 다운로드", "下载完整安装程序", "下載完整安裝程式"),
    "Windows did not start the installer": ("Windows가 설치 프로그램을 실행하지 않았습니다", "Windows 未能启动安装程序", "Windows 未能啟動安裝程式"),
    "The update is ready: it is applied the next time kukkiri starts.": ("업데이트가 준비되었습니다. 다음에 kukkiri를 시작할 때 적용됩니다.", "更新已就绪：下次启动 kukkiri 时生效。", "更新已就緒：下次啟動 kukkiri 時生效。"),
    "Skip this version": ("이 버전 건너뛰기", "跳过此版本", "略過此版本"),
    "Available when the current restore has ended": ("현재 복원이 끝나면 사용할 수 있습니다", "当前修复结束后可用", "目前的修復結束後可用"),
    "To update: {command}": ("업데이트하려면: {command}", "更新方法：{command}", "更新方法：{command}"),
    "This update replaces Python and PyTorch too: the full installer, a 3.2 GB download.": (
        "이 업데이트는 Python과 PyTorch도 교체합니다: 전체 설치 프로그램(3.2GB 다운로드).",
        "此更新也会替换 Python 和 PyTorch：需要完整安装程序（下载 3.2 GB）。",
        "此更新也會替換 Python 和 PyTorch：需要完整安裝程式（下載 3.2 GB）。",
    ),
    "Downloading the update": ("업데이트 다운로드 중", "正在下载更新", "正在下載更新"),
    "Checking the update.": ("업데이트 확인 중.", "正在检查更新。", "正在檢查更新。"),
    "The update failed: {why}": ("업데이트 실패: {why}", "更新失败：{why}", "更新失敗：{why}"),
    "the download does not match the release (checksum)": ("다운로드한 파일이 릴리스와 일치하지 않습니다(체크섬)", "下载的文件与发布版本不一致（校验和）", "下載的檔案與發布版本不一致（校驗和）"),
    "the release does not list the installer's checksum": ("릴리스에 설치 프로그램의 체크섬이 없습니다", "发布版本未列出安装程序的校验和", "發布版本未列出安裝程式的校驗和"),
    "Checking": ("확인 중", "正在检查", "正在檢查"),
    "Cutting section": ("구간 자르는 중", "正在截取片段", "正在擷取片段"),
    "Cancelled": ("취소됨", "已取消", "已取消"),
    "Stopped": ("중지됨", "已停止", "已停止"),
    "With kiyo-ltx on a GPU with less than 15 GB of memory (20 GB for videos above 1080p) the video is restored in "
    "passes and written in the last one: Watch turns on near the end.": (
        "메모리가 15GB 미만인 GPU(1080p를 넘는 동영상은 20GB 미만)에서 kiyo-ltx는 여러 단계로 복원하며 마지막 단계에서 동영상을 기록합니다. 보기 버튼은 거의 끝날 때 켜집니다.",
        "在显存少于 15 GB（高于 1080p 的视频为 20 GB）的 GPU 上，kiyo-ltx 分多遍修复，并在最后一遍写入视频：观看按钮会在接近结束时才可用。",
        "在顯示記憶體少於 15 GB（高於 1080p 的影片為 20 GB）的 GPU 上，kiyo-ltx 分多次修復，並在最後一次寫入影片：觀看按鈕會在接近結束時才可用。",
    ),
    "Watch": ("보기", "观看", "觀看"),
    "Play the video being restored while it is restored, in VLC": (
        "복원 중인 동영상을 복원하는 동안 VLC에서 재생합니다",
        "在修复过程中用 VLC 播放正在修复的视频",
        "在修復過程中用 VLC 播放正在修復的影片",
    ),
    "To watch a video while it is restored, install VLC (videolan.org): kukkiri opens it there and it keeps playing as "
    "the restore goes on. The finished video plays in any player.": (
        "복원 중에 동영상을 보려면 VLC(videolan.org)를 설치하세요. kukkiri가 VLC에서 열고, 복원이 진행되는 동안 계속 "
        "재생됩니다. 완성된 동영상은 어떤 플레이어에서나 재생됩니다.",
        "要在修复过程中观看视频，请安装 VLC（videolan.org）：kukkiri 会用它打开，并随修复进度持续播放。修复完成的视频可用任何播放器播放。",
        "要在修復過程中觀看影片，請安裝 VLC（videolan.org）：kukkiri 會用它開啟，並隨修復進度持續播放。修復完成的影片可用任何播放器播放。",
    ),
    "Done": ("완료", "完成", "完成"),
    "Skipped: {reason}": ("건너뜀: {reason}", "已跳过：{reason}", "已略過：{reason}"),
    "nothing to restore": ("복원할 부분 없음", "没有需要修复的内容", "沒有需要修復的內容"),
    "already uncensored or restored": ("이미 무수정이거나 복원됨", "已无码或已修复", "已無碼或已修復"),
    "Failed (exit {code}), see log": ("실패 (코드 {code}), 로그 참조", "失败（代码 {code}），请查看日志", "失敗（代碼 {code}），請查看記錄"),
    "Add videos or drop them here. Double-click a row to watch it while it is restored, or to open it when done.": (
        "동영상을 추가하거나 여기로 끌어다 놓으세요. 행을 더블클릭하면 복원 중에는 재생하고, 완료되면 엽니다.",
        "添加视频或拖放到此处。双击某一行，修复中可观看，完成后即可打开。",
        "新增影片或拖放到此處。按兩下某一列，修復中可觀看，完成後即可開啟。",
    ),
    "Stopped.": ("중지됨.", "已停止。", "已停止。"),
    "Queue finished.": ("대기열 완료.", "队列已完成。", "佇列已完成。"),
    "kukkiri needs the {model} model weights (about {size}). Download them now into\n{weights}?": (
        "kukkiri에 {model} 모델 파일(약 {size})이 필요합니다. 지금 다음 위치로 다운로드할까요?\n{weights}",
        "kukkiri 需要 {model} 模型文件（约 {size}）。现在下载到以下位置吗？\n{weights}",
        "kukkiri 需要 {model} 模型檔案（約 {size}）。現在下載到以下位置嗎？\n{weights}",
    ),
    "A video is still being restored. Stop it and quit?": (
        "아직 동영상을 복원하고 있습니다. 중지하고 종료할까요?",
        "仍有视频正在修复。要停止并退出吗？",
        "仍有影片正在修復。要停止並結束嗎？",
    ),
    "Checking…": ("확인 중…", "正在检查…", "正在檢查…"),
    "Check again": ("다시 확인", "重新检查", "重新檢查"),
    "Close": ("닫기", "关闭", "關閉"),
    "The check could not run (exit {code}):": ("점검을 실행할 수 없습니다 (코드 {code}):", "无法运行检查（代码 {code}）：", "無法執行檢查（代碼 {code}）："),
    "Graphics card": ("그래픽 카드", "显卡", "顯示卡"),
    "NVIDIA driver": ("NVIDIA 드라이버", "NVIDIA 驱动程序", "NVIDIA 驅動程式"),
    "GPU memory": ("GPU 메모리", "显存", "顯示記憶體"),
    "Free disk space": ("디스크 여유 공간", "可用磁盘空间", "可用磁碟空間"),
    "Model files ({model})": ("모델 파일 ({model})", "模型文件（{model}）", "模型檔案（{model}）"),
    "GPU preparation": ("GPU 준비", "GPU 准备", "GPU 準備"),
    "no NVIDIA GPU found": ("NVIDIA GPU를 찾을 수 없음", "未找到 NVIDIA 显卡", "找不到 NVIDIA 顯示卡"),
    "{name}: needs a GTX 16-series / RTX 20-series or newer": (
        "{name}: GTX 16 시리즈 / RTX 20 시리즈 이상이 필요합니다",
        "{name}：需要 GTX 16 系列 / RTX 20 系列或更新的显卡",
        "{name}：需要 GTX 16 系列 / RTX 20 系列或更新的顯示卡",
    ),
    "{version}: update to 580 or newer (nvidia.com/drivers)": (
        "{version}: 580 이상으로 업데이트하세요 (nvidia.com/drivers)",
        "{version}：请更新到 580 或更高版本（nvidia.com/drivers）",
        "{version}：請更新到 580 或更新版本（nvidia.com/drivers）",
    ),
    "{free} of {total} GB free": ("{total} GB 중 {free} GB 사용 가능", "{total} GB 中可用 {free} GB", "{total} GB 中可用 {free} GB"),
    "{free} of {total} GB free: close other programs using the GPU": (
        "{total} GB 중 {free} GB 사용 가능: GPU를 사용하는 다른 프로그램을 닫으세요",
        "{total} GB 中可用 {free} GB：请关闭其他占用显卡的程序",
        "{total} GB 中可用 {free} GB：請關閉其他使用顯示卡的程式",
    ),
    "{free} GB free on {path}": ("{path}에 {free} GB 여유", "{path} 可用 {free} GB", "{path} 可用 {free} GB"),
    "{free} GB free on {path}: free some space before restoring": (
        "{path}에 {free} GB 여유: 복원 전에 공간을 확보하세요",
        "{path} 可用 {free} GB：请先释放空间",
        "{path} 可用 {free} GB：請先釋放空間",
    ),
    "downloaded and verified": ("다운로드 및 확인 완료", "已下载并验证", "已下載並驗證"),
    "{model} on this machine": ("이 컴퓨터에서 {model}", "本机上的 {model}", "本機上的 {model}"),
    "needs an NVIDIA GPU: pick {other}": ("NVIDIA GPU가 필요합니다: {other}을(를) 선택하세요", "需要 NVIDIA GPU：请选择 {other}", "需要 NVIDIA GPU：請選擇 {other}"),
    "needs a GPU with 8 GB or more ({gb} GB here): pick {other}": (
        "8 GB 이상의 GPU가 필요합니다 (현재 {gb} GB): {other}을(를) 선택하세요",
        "需要 8 GB 或以上显存的 GPU（本机 {gb} GB）：请选择 {other}",
        "需要 8 GB 或以上顯示記憶體的 GPU（本機 {gb} GB）：請選擇 {other}",
    ),
    "runs ({gb} GB GPU), slower than on 32 GB; for VR video pick {other}": (
        "실행 가능 ({gb} GB GPU), 32 GB보다 느림; VR 동영상은 {other}을(를) 선택하세요",
        "可以运行（{gb} GB 显存），比 32 GB 慢；VR 视频请选择 {other}",
        "可以執行（{gb} GB 顯示記憶體），比 32 GB 慢；VR 影片請選擇 {other}",
    ),
    "runs at full speed, VR included": ("VR 포함 최고 속도로 실행", "全速运行，包括 VR", "全速執行，包括 VR"),
    "{free} GB free on {path}: the {model} download needs about {size}": (
        "{path}에 {free} GB 여유: {model} 다운로드에 약 {size} 필요",
        "{path} 可用 {free} GB：{model} 下载约需 {size}",
        "{path} 可用 {free} GB：{model} 下載約需 {size}",
    ),
    "not downloaded yet: the first restore downloads them (about {size})": (
        "아직 다운로드하지 않음: 첫 복원 시 다운로드됩니다 (약 {size})",
        "尚未下载：首次修复时会自动下载（约 {size}）",
        "尚未下載：首次修復時會自動下載（約 {size}）",
    ),
    "damaged: delete {path} and restore again to download them anew": (
        "손상됨: {path} 폴더를 삭제한 뒤 다시 복원하면 새로 다운로드됩니다",
        "已损坏：删除 {path} 后再次修复即可重新下载",
        "已損壞：刪除 {path} 後再次修復即可重新下載",
    ),
    "not found": ("찾을 수 없음", "未找到", "找不到"),
    "done": ("완료", "已完成", "已完成"),
    "not yet: the first restore takes 10 to 20 minutes longer": (
        "아직 안 됨: 첫 복원은 10~20분 더 걸립니다",
        "尚未完成：首次修复会多花 10 到 20 分钟",
        "尚未完成：首次修復會多花 10 到 20 分鐘",
    ),
}
_COLUMN = {"ko": 0, "zh_CN": 1, "zh_TW": 2}
_lang = "en"


def system_language(locale_name: str) -> str:
    if locale_name.startswith("ko"):
        return "ko"
    if locale_name.startswith("zh"):
        return "zh_TW" if any(t in locale_name for t in ("TW", "HK", "MO", "Hant")) else "zh_CN"
    return "en"


def set_language(lang: str) -> None:
    global _lang
    _lang = lang if lang in LANGUAGES else "en"


def language() -> str:
    return _lang


def tr(key: str, **kw) -> str:
    row = _STRINGS.get(key)
    text = row[_COLUMN[_lang]] if row and _lang in _COLUMN else key
    return text.format(**kw) if kw else text
