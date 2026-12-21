"use strict";

const byId = (id) => document.getElementById(id);
const form = byId("controls");
const sampleInput = byId("sample");
const uploadInput = byId("upload");
const runButton = byId("run");
const preview = byId("input-preview");
const previewBox = byId("input-preview-box");
const cocoDialog = byId("coco-dialog");
const matchDialog = byId("match-dialog");
const topK = byId("top-k");
const relevantOnly = byId("only-relevant");
const stages = [...document.querySelectorAll("[data-stage]")];
const decimal = new Intl.NumberFormat("vi-VN", {
  minimumFractionDigits: 3,
  maximumFractionDigits: 3,
});

const pages = {
  rice: {
    assignment: "Bài 1.2",
    title: "Tiền xử lý và đếm hạt gạo",
    description: "Theo dõi ảnh qua các bước lọc nhiễu, phân đoạn và đánh dấu từng hạt bằng OpenCV.",
    output: "Kết quả xử lý",
    label: "Phân đoạn",
    action: "Chạy đếm hạt",
    loading: "Đang tiền xử lý và đếm hạt…",
  },
  search: {
    assignment: "Bài 2.8",
    title: "Truy vấn ảnh đa đối tượng",
    description: "Dùng DINOv2 để tìm ảnh gần nhất trong kho 384 ảnh COCO dựa trên nội dung trực quan.",
    output: "Ảnh tương đồng",
    label: "Thứ hạng theo cosine",
    action: "Tìm ảnh tương tự",
    loading: "Đang truy vấn. Lần đầu có thể cần tải trọng số và lập chỉ mục…",
  },
};

const stageText = {
  median: ["Lọc trung vị 3 × 3", "Trung vị lân cận làm giảm các điểm nhiễu sáng hoặc tối cô lập."],
  fft: ["Hiệu chỉnh FFT 2D", "Dò đỉnh phổ để tách thành phần sáng tối lặp lại theo chu kỳ."],
  contrast: ["Sau bù nền và tăng tương phản", "Ước lượng nền và chuẩn hóa theo lân cận để tách hạt khỏi nền."],
  mask: ["Mặt nạ Otsu", "Ngưỡng Otsu tách vùng sáng khỏi nền trước phép mở hình thái và đếm vùng."],
  count: ["Đường viền và tâm hạt", "Đường viền và chấm màu đánh dấu vùng và tâm hạt đã được bộ đếm giữ lại."],
};

const states = {
  rice: { sample: "", file: null, previewUrl: "", result: null, request: null, error: "", stage: "count" },
  search: { sample: "", file: null, previewUrl: "", result: null, request: null, error: "" },
};
let mode = "rice";
let catalogue;
const searchImages = new Map();
const cocoBrowser = { images: null, page: 0, error: "" };
const imagesPerPage = 12;

function setStatus(message, error = false) {
  byId("status").textContent = message;
  byId("status").classList.toggle("error", error);
}

function renderControls() {
  const state = states[mode];
  const item = mode === "search"
    ? searchImages.get(state.sample)
    : catalogue?.rice.find(({ id }) => id === state.sample);
  const source = state.previewUrl || item?.image;
  preview.hidden = !source;
  byId("preview-placeholder").hidden = Boolean(source);
  if (source) preview.src = source;
  else preview.removeAttribute("src");
  byId("input-caption").textContent = state.file?.name || item?.label || item?.id || "Chọn một ảnh để bắt đầu.";
  sampleInput.value = state.sample;
  runButton.disabled = !catalogue || Boolean(state.request) || (!state.sample && !state.file);
  runButton.firstChild.nodeValue = state.request ? "Đang xử lý " : pages[mode].action + " ";
  setStatus(state.request ? pages[mode].loading : state.error, Boolean(state.error));
}

function renderStage(result, stage) {
  const [title, note] = stageText[stage];
  const image = byId("after");
  image.src = result.stages[stage];
  image.alt = title;
  byId("stage-title").textContent = title;
  byId("stage-note").textContent = note;
  for (const button of stages) {
    button.setAttribute("aria-pressed", String(button.dataset.stage === stage));
  }
}

function renderRice(state) {
  const result = state.result;
  byId("metric-value").textContent = result.count;
  byId("metric-label").textContent = "hạt gạo";
  byId("before").src = result.stages.original;
  byId("size-value").textContent = result.width + " × " + result.height + " px";
  byId("threshold-value").textContent = result.threshold;
  byId("periodic-value").textContent = result.periodic ? "Có hiệu chỉnh" : "Không phát hiện";
  renderStage(result, state.stage);
}

function matchCard(match, index) {
  const card = document.createElement("li");
  card.className = "match";
  const figure = document.createElement("button");
  figure.type = "button";
  figure.className = "match-figure";
  figure.setAttribute("aria-label", "Đối chiếu ảnh hạng " + (index + 1));
  figure.addEventListener("click", () => openComparison(match, index));
  const image = document.createElement("img");
  image.src = match.image;
  image.alt = match.labels.join(", ");
  const rank = document.createElement("span");
  rank.className = "rank";
  rank.textContent = index + 1;
  figure.append(image, rank);

  const body = document.createElement("div");
  body.className = "match-body";
  const score = document.createElement("p");
  score.className = "match-score";
  score.textContent = "Cosine " + decimal.format(match.score);
  const labels = document.createElement("p");
  labels.className = "match-labels";
  labels.textContent = match.labels.join(", ");
  body.append(score, labels);
  if (match.relevant !== null) {
    card.dataset.relevant = match.relevant;
    const grade = document.createElement("p");
    grade.className = "match-grade";
    grade.textContent = (match.relevant ? "Đạt" : "Chưa đạt") + " · J = " + decimal.format(match.jaccard);
    body.append(grade);
  }
  const again = document.createElement("button");
  again.type = "button";
  again.className = "match-use";
  again.textContent = "Truy vấn từ ảnh này →";
  again.addEventListener("click", () => queryFromImage({ id: match.name, image: match.image }));
  body.append(again);
  card.append(figure, body);
  return card;
}

function renderMatches(result) {
  const labelled = result.query_labels.length > 0;
  const filtering = labelled && relevantOnly.checked;
  const cards = [];
  result.results.forEach((match, index) => {
    if (!filtering || match.relevant) cards.push(matchCard(match, index));
  });
  byId("matches").replaceChildren(...cards);
  byId("filter-label").hidden = !labelled;
  byId("no-matches").hidden = cards.length !== 0;
  byId("shown-count").textContent = filtering ? "Đang xem " + cards.length + "/" + result.results.length : "";
}

function renderSearch(state) {
  const result = state.result;
  const labelled = result.query_labels.length > 0;
  const count = result.results.length;
  const hits = result.results.filter(({ relevant }) => relevant).length;
  byId("metric-value").textContent = labelled ? hits + "/" + count : count;
  byId("metric-label").textContent = labelled ? "ảnh đạt tiêu chí" : "ảnh trả về";
  renderMatches(result);
  byId("query-labels").textContent = labelled ? "Nhãn truy vấn · " + result.query_labels.join(", ") : "";
  byId("search-dimensions").textContent = result.dimensions.toLocaleString("vi-VN") + " chiều mỗi vector";
  byId("search-note").textContent = labelled
    ? "Ảnh đạt tiêu chí khi có ít nhất hai nhãn chung và Jaccard ≥ 0,50. Nhãn COCO dùng để đối chiếu sau khi xếp hạng."
    : "Ảnh tải lên không có nhãn tham chiếu. Danh sách được xếp theo cosine.";
}

function openComparison(match, index) {
  const labels = states.search.result.query_labels;
  const labelled = labels.length > 0;
  const common = labels.filter((label) => match.labels.includes(label));
  const missing = labels.filter((label) => !match.labels.includes(label));
  byId("match-rank").textContent = "Hạng " + (index + 1);
  byId("detail-query").src = preview.src;
  byId("detail-image").src = match.image;
  byId("detail-caption").textContent = match.name;
  byId("detail-score").textContent = decimal.format(match.score);
  byId("detail-jaccard-box").hidden = !labelled;
  byId("detail-common-box").hidden = !labelled;
  byId("detail-missing-box").hidden = !labelled;
  if (labelled) {
    byId("detail-jaccard").textContent = decimal.format(match.jaccard);
    byId("detail-common").textContent = common.join(", ") || "Không có";
    byId("detail-missing").textContent = missing.join(", ") || "Không có";
  }
  byId("detail-query-again").onclick = () => queryFromImage({ id: match.name, image: match.image });
  matchDialog.showModal();
}

function queryFromImage(item) {
  if (cocoDialog.open) cocoDialog.close();
  if (matchDialog.open) matchDialog.close();
  if (!searchImages.has(item.id)) searchImages.set(item.id, item);
  chooseSample(item.id);
  run();
}

function catalogCard(item) {
  const card = document.createElement("li");
  const button = document.createElement("button");
  button.type = "button";
  button.className = "catalog-pick";
  button.setAttribute("aria-label", "Truy vấn ảnh " + item.id + " · " + item.labels.join(", "));
  const image = document.createElement("img");
  image.src = item.image;
  image.alt = "";
  image.loading = "lazy";
  const caption = document.createElement("span");
  caption.textContent = item.labels.join(", ");
  caption.title = caption.textContent;
  button.append(image, caption);
  button.addEventListener("click", () => queryFromImage(item));
  card.append(button);
  return card;
}

function renderCocoBrowser() {
  const status = byId("coco-status");
  const grid = byId("coco-images");
  const pager = byId("coco-pager");
  if (!cocoBrowser.images) {
    status.textContent = cocoBrowser.error || "Đang tải danh sách ảnh COCO…";
    grid.replaceChildren();
    pager.hidden = true;
    return;
  }
  const source = byId("coco-source").value;
  const terms = byId("coco-filter").value.toLowerCase().split(",").map((term) => term.trim()).filter(Boolean);
  const matching = cocoBrowser.images.filter((item) => {
    if (source && source !== item.split) return false;
    return terms.every((term) => item.id.includes(term) || item.labels.some((label) => label.includes(term)));
  });
  const pageCount = Math.ceil(matching.length / imagesPerPage);
  const start = cocoBrowser.page * imagesPerPage;
  grid.replaceChildren(...matching.slice(start, start + imagesPerPage).map(catalogCard));
  status.textContent = matching.length ? matching.length + " ảnh phù hợp" : "Không tìm thấy ảnh phù hợp.";
  pager.hidden = pageCount <= 1;
  byId("coco-page").textContent = (cocoBrowser.page + 1) + " / " + pageCount;
  byId("coco-back").disabled = cocoBrowser.page === 0;
  byId("coco-next").disabled = cocoBrowser.page + 1 >= pageCount;
}

async function openCocoBrowser() {
  cocoBrowser.error = "";
  cocoDialog.showModal();
  renderCocoBrowser();
  if (cocoBrowser.images) return;
  try {
    const response = await fetch("/api/coco");
    if (!response.ok) throw new Error("Không tải được danh sách ảnh COCO.");
    const result = await response.json();
    cocoBrowser.images = result.images;
  } catch (error) {
    cocoBrowser.error = error.message;
  }
  renderCocoBrowser();
}

function renderResult() {
  const state = states[mode];
  const ready = Boolean(state.result);
  byId("result-metric").hidden = !ready;
  byId("rice-result").hidden = !ready || mode !== "rice";
  byId("search-result").hidden = !ready || mode !== "search";
  byId("empty").hidden = ready;
  byId("empty").textContent = state.request ? pages[mode].loading : "Chọn ảnh và chạy để xem kết quả.";
  byId("output").setAttribute("aria-busy", String(Boolean(state.request)));
  if (ready) {
    if (mode === "rice") renderRice(state);
    else renderSearch(state);
  }
}

function invalidate(state) {
  state.request?.abort();
  state.request = null;
  state.result = null;
  state.error = "";
}

function chooseSample(id) {
  const state = states[mode];
  invalidate(state);
  if (state.previewUrl) URL.revokeObjectURL(state.previewUrl);
  state.previewUrl = "";
  state.file = null;
  state.sample = id;
  if (mode === "search") relevantOnly.checked = false;
  uploadInput.value = "";
  renderControls();
  renderResult();
}

function selectMode() {
  mode = location.hash === "#truy-van" ? "search" : "rice";
  const page = pages[mode];
  const state = states[mode];
  byId("assignment").textContent = page.assignment;
  byId("page-title").textContent = page.title;
  byId("page-description").textContent = page.description;
  byId("output-label").textContent = page.label;
  byId("output-title").textContent = page.output;
  for (const key of Object.keys(states)) {
    const link = byId("nav-" + key);
    if (key === mode) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  byId("rice-settings").hidden = mode !== "rice";
  byId("search-settings").hidden = mode !== "search";
  byId("open-coco").hidden = mode !== "search";
  byId("sample-label").textContent = mode === "search" ? "Mẫu nhanh" : "Ảnh mẫu";
  byId("upload-hint").textContent = mode === "search"
    ? "Có thể kéo ảnh vào khung xem trước · ≤ 12 MiB"
    : "PNG, JPG, WebP · ≤ 12 MiB";
  uploadInput.value = "";

  if (catalogue) {
    const options = catalogue[mode].map(({ id, label }) => new Option(label, id));
    sampleInput.replaceChildren(new Option("Chọn ảnh mẫu", ""), ...options);
    sampleInput.disabled = false;
  }
  renderControls();
  renderResult();
  if (catalogue && state.sample && !state.result && !state.request && !state.error) {
    run();
  }
}

async function run() {
  const workingMode = mode;
  const state = states[workingMode];
  if (state.request || (!state.sample && !state.file)) return;
  const controller = new AbortController();
  state.request = controller;
  state.error = "";
  state.result = null;

  const params = new URLSearchParams();
  if (state.sample) params.set("sample", state.sample);
  if (workingMode === "rice") {
    params.set("foreground", byId("foreground").value);
    state.stage = "count";
  } else {
    params.set("model", byId("model").value);
    params.set("k", byId("top-k").value);
  }
  renderControls();
  renderResult();
  try {
    const response = await fetch("/api/" + workingMode + "?" + params, {
      method: "POST",
      body: state.file ?? undefined,
      signal: controller.signal,
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "Không thể xử lý ảnh.");
    if (state.request === controller) state.result = result;
  } catch (error) {
    if (state.request === controller) state.error = error.message;
  } finally {
    if (state.request === controller) {
      state.request = null;
      if (workingMode === mode) {
        renderControls();
        renderResult();
      }
    }
  }
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  run();
});
sampleInput.addEventListener("change", () => {
  chooseSample(sampleInput.value);
  if (mode === "search") run();
});

function chooseUpload(file) {
  if (!file) return;
  const state = states[mode];
  if (file.size > 12 * 1024 * 1024) {
    state.error = "Tệp ảnh vượt dung lượng 12 MiB.";
    uploadInput.value = "";
  } else {
    invalidate(state);
    if (state.previewUrl) URL.revokeObjectURL(state.previewUrl);
    state.file = file;
    state.previewUrl = URL.createObjectURL(file);
    state.sample = "";
    if (mode === "search") relevantOnly.checked = false;
  }
  renderControls();
  renderResult();
  if (mode === "search" && !state.error) run();
}

uploadInput.addEventListener("change", () => chooseUpload(uploadInput.files[0]));
previewBox.addEventListener("dragover", (event) => {
  event.preventDefault();
  previewBox.classList.toggle("drag-target", mode === "search");
});
previewBox.addEventListener("dragleave", () => previewBox.classList.remove("drag-target"));
previewBox.addEventListener("drop", (event) => {
  event.preventDefault();
  previewBox.classList.remove("drag-target");
  if (mode === "search") {
    uploadInput.value = "";
    chooseUpload(event.dataTransfer.files[0]);
  }
});
byId("open-coco").addEventListener("click", openCocoBrowser);
cocoDialog.addEventListener("keydown", (event) => {
  if (event.key === "Escape") {
    event.preventDefault();
    cocoDialog.close();
  }
});
for (const [id, event] of [["coco-filter", "input"], ["coco-source", "change"]]) {
  byId(id).addEventListener(event, () => {
    cocoBrowser.page = 0;
    renderCocoBrowser();
  });
}
for (const [id, offset] of [["coco-back", -1], ["coco-next", 1]]) {
  byId(id).addEventListener("click", () => {
    cocoBrowser.page += offset;
    renderCocoBrowser();
  });
}
relevantOnly.addEventListener("change", () => renderMatches(states.search.result));
topK.addEventListener("input", () => { byId("top-k-value").textContent = topK.value; });
for (const id of ["foreground", "model", "top-k"]) {
  byId(id).addEventListener("change", () => {
    invalidate(states[mode]);
    renderControls();
    renderResult();
    if (mode === "search") run();
  });
}
for (const button of stages) {
  button.addEventListener("click", () => {
    const state = states.rice;
    if (!state.result) return;
    state.stage = button.dataset.stage;
    renderStage(state.result, state.stage);
  });
}
window.addEventListener("hashchange", selectMode);

async function start() {
  try {
    const response = await fetch("/api/samples");
    if (!response.ok) throw new Error("Không tải được danh sách ảnh mẫu.");
    catalogue = await response.json();
    for (const item of catalogue.search) searchImages.set(item.id, item);
    for (const key of Object.keys(states)) states[key].sample = catalogue[key][0].id;
    selectMode();
  } catch (error) {
    setStatus(error.message, true);
  }
}

start();
