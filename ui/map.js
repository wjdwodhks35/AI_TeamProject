// 서울 자치구 선택 지도.
//
// 지도는 입력 장치일 뿐이고, 실제 값은 기존 <select id="district"> 가 그대로 들고 있다.
// 그래서 입력 수집(collectFeatures)과 422 오류 표시는 손댈 필요가 없다.

import { MAP_HEIGHT, MAP_WIDTH, RIVER, SEOUL_GEO } from "./seoul-geo.js";

const SVG_NS = "http://www.w3.org/2000/svg";

/**
 * 자치구별 색상환 각도(0~359).
 *
 * 공식 '자치구 대표색' 같은 건 없어서 직접 배정했다. 색상환을 25등분한 뒤,
 * 경계를 맞댄 구끼리 색이 비슷해지지 않도록 인접 관계를 계산해 배치했다.
 * 맞닿은 구 사이 색상 거리는 최소 44°다.
 *
 * 실제 색은 style.css 에서 이 값으로 만든다. 채도를 아주 낮게 줘서 거의 무채색으로
 * 보이지만, 맞닿은 구끼리는 여전히 미세하게 달라 경계가 읽힌다.
 */
const DISTRICT_HUE = {
  강남구: 187, 강동구: 72, 강북구: 144, 강서구: 317, 관악구: 43,
  광진구: 14, 구로구: 245, 금천구: 331, 노원구: 216, 도봉구: 288,
  동대문구: 202, 동작구: 259, 마포구: 173, 서대문구: 58, 서초구: 115,
  성동구: 101, 성북구: 29, 송파구: 274, 양천구: 158, 영등포구: 86,
  용산구: 0, 은평구: 346, 종로구: 302, 중구: 230, 중랑구: 130,
};

/** 지도 위 라벨. '강남구' → '강남'. '중구' 처럼 두 글자면 그대로 둔다. */
function shortLabel(name) {
  return name.length <= 2 ? name : name.slice(0, -1);
}

/**
 * 법정동 경계는 170KB 라서 처음부터 받지 않는다. 구를 확대할 때 한 번만 받는다.
 * 전체 지도만 보고 끝내는 사람은 받지 않아도 된다.
 */
let dongGeoPromise = null;
function loadDongGeo() {
  dongGeoPromise ??= import("./seoul-dong-geo.js").then((m) => m.SEOUL_DONG_GEO);
  return dongGeoPromise;
}

function createDong(dong) {
  const group = document.createElementNS(SVG_NS, "g");
  group.setAttribute("class", "dong");
  group.dataset.dong = dong.name;

  const title = document.createElementNS(SVG_NS, "title");
  title.textContent = dong.name;

  const path = document.createElementNS(SVG_NS, "path");
  path.setAttribute("d", dong.d);

  const label = document.createElementNS(SVG_NS, "text");
  label.setAttribute("x", dong.lx);
  label.setAttribute("y", dong.ly);
  label.textContent = dong.name;

  group.append(title, path, label);
  return group;
}

/**
 * 거래가 없는 동들을 **하나의 도형으로** 그린다.
 *
 * 동이 34개인 구에서 고를 수 없는 동이 20개면, 그 사이 경계선이 전부 보여서 지도가
 * 복잡해 보인다. 고를 수도 없는 칸들을 굳이 나눠 보여 줄 이유가 없다. 여러 동의
 * path 를 한 요소에 이어 붙이고 **테두리를 그리지 않으면** 서로 맞닿은 선이 사라져
 * 한 덩어리로 읽힌다. 바깥 경계는 옆에 있는 선택 가능한 동들의 선이 그려 준다.
 */
function createEmptyArea(dongs) {
  const group = document.createElementNS(SVG_NS, "g");
  group.setAttribute("class", "dong-empty");

  const title = document.createElementNS(SVG_NS, "title");
  title.textContent = `거래 없음 (${dongs.length}개 동)`;

  const path = document.createElementNS(SVG_NS, "path");
  path.setAttribute("d", dongs.map((d) => d.d).join(""));

  group.append(title, path);
  return group;
}

function createDistrict(gu) {
  const group = document.createElementNS(SVG_NS, "g");
  group.setAttribute("class", "gu");
  group.dataset.district = gu.name;
  // 색상값만 넘기고 실제 칠은 CSS 가 한다. 규칙 하나로 25개 구를 다 칠할 수 있다.
  group.style.setProperty("--gu-h", DISTRICT_HUE[gu.name] ?? 0);

  // <title> 이 첫 자식이어야 브라우저 기본 툴팁으로 뜬다.
  const title = document.createElementNS(SVG_NS, "title");
  title.textContent = gu.name;

  const path = document.createElementNS(SVG_NS, "path");
  path.setAttribute("d", gu.d);

  const label = document.createElementNS(SVG_NS, "text");
  label.setAttribute("x", gu.lx);
  label.setAttribute("y", gu.ly);
  label.textContent = shortLabel(gu.name);

  group.append(title, path, label);
  return group;
}

const FULL_VIEW = [0, 0, MAP_WIDTH, MAP_HEIGHT];
const ZOOM_MS = 260;

// 대상 둘레에 남기는 여백 (대상 크기 대비). 동은 구보다 훨씬 작아서 딱 맞게 잡으면
// 어디를 보고 있는지 알 수 없다. 이웃 동이 같이 보이도록 여백을 넉넉히 준다.
// 구도 0.06 으로 딱 맞춰 뒀더니 이웃 구가 가장자리에 조각으로만 걸쳐서 오히려
// 지저분했다. 한 겹 둘러 보이게 넓혔다.
const PADDING_DISTRICT = 0.16;
const PADDING_DONG = 0.4;

// 더는 확대하지 않는 한계. 당산동1가처럼 아주 작은 동까지 꽉 채우면 배경이 사라져서
// 오히려 위치를 못 읽는다.
const MIN_VIEW_WIDTH = MAP_WIDTH / 7;

/** 대상이 화면을 채우도록 viewBox 를 계산한다. 가로세로 비율은 그대로 둔다. */
function frameFor(box, padding) {
  const pad = Math.max(box.width, box.height) * padding;
  const ratio = MAP_WIDTH / MAP_HEIGHT;
  let w = box.width + pad * 2;
  let h = box.height + pad * 2;
  [w, h] = w / h > ratio ? [w, w / ratio] : [h * ratio, h];
  if (w < MIN_VIEW_WIDTH) [w, h] = [MIN_VIEW_WIDTH, MIN_VIEW_WIDTH / ratio];
  return [box.x + box.width / 2 - w / 2, box.y + box.height / 2 - h / 2, w, h];
}

/**
 * 지도를 그리고 select 와 양방향으로 묶는다.
 *
 * 자치구를 고르면 그 구로 확대하면서 법정동 경계를 덮어 그린다. 거기서 동을 누르면
 * 동까지 고를 수 있다. 값은 전부 기존 select 들이 들고 있고 지도는 입력 수단일 뿐이다.
 *
 * @param {HTMLElement} container 지도를 넣을 자리
 * @param {HTMLSelectElement} select 자치구 값을 들고 있는 요소
 * @param {HTMLSelectElement} dongSelect 법정동 값을 들고 있는 요소
 * @returns {{ syncDongs: () => void }} 동 목록이 바뀐 뒤 호출하면 지도를 다시 맞춘다
 */
export function setupDistrictMap(container, select, dongSelect) {
  const svg = document.createElementNS(SVG_NS, "svg");
  svg.setAttribute("viewBox", FULL_VIEW.join(" "));
  svg.setAttribute("class", "seoul-map");
  // 키보드 사용자는 select 로 고르면 되므로 지도는 보조 수단으로 둔다.
  svg.setAttribute("role", "presentation");

  const groups = new Map();
  for (const gu of SEOUL_GEO) {
    const group = createDistrict(gu);
    groups.set(gu.name, group);
    svg.append(group);
  }

  // 동 레이어는 구 위에 겹친다. 마지막에 append 해야 클릭이 동에 먼저 닿는다.
  const dongLayer = document.createElementNS(SVG_NS, "g");
  dongLayer.setAttribute("class", "dong-layer");
  svg.append(dongLayer);

  // 한강은 맨 위에 깐다. 구·동 도형이 강 수면까지 덮고 있어서, 아래에 두면 가린다.
  // 클릭은 그대로 아래로 흘려보낸다 (CSS pointer-events: none).
  const river = document.createElementNS(SVG_NS, "path");
  river.setAttribute("class", "river");
  river.setAttribute("d", RIVER);
  const riverTitle = document.createElementNS(SVG_NS, "title");
  riverTitle.textContent = "한강";
  river.append(riverTitle);
  svg.append(river);

  const reset = document.createElement("button");
  reset.type = "button";
  reset.className = "map-reset";
  reset.textContent = "뒤로";
  reset.hidden = true;

  let current = FULL_VIEW.slice();
  let frame = 0;

  function applyView(view) {
    svg.setAttribute("viewBox", view.join(" "));
    // 글자는 사용자 좌표계라 확대하면 같이 커진다. 배율만큼 되돌려 크기를 유지한다.
    svg.style.setProperty("--map-scale", (view[2] / MAP_WIDTH).toFixed(4));
  }

  function moveTo(target, settled = () => {}) {
    cancelAnimationFrame(frame);
    const reduced = window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
    const from = current.slice();
    const start = performance.now();
    current = target;
    if (reduced) {
      applyView(target);
      settled();
      return;
    }
    const step = (now) => {
      const t = Math.min((now - start) / ZOOM_MS, 1);
      const ease = 1 - (1 - t) ** 3;
      applyView(from.map((v, i) => v + (target[i] - v) * ease));
      if (t < 1) frame = requestAnimationFrame(step);
      else settled();
    };
    frame = requestAnimationFrame(step);
  }

  /**
   * 동 이름을 적을 자리가 있는 곳에만 적는다.
   *
   * 영등포구는 동이 34개인데 당산동1~6가처럼 작은 동이 몰려 있다. 전부 적으면
   * 글자가 서로 겹쳐서 하나도 못 읽는다. 큰 동부터 자리를 잡고, 자기 영역 밖으로
   * 넘치거나 이미 적은 이름과 겹치면 그 이름은 적지 않는다. 안 적힌 동도 누르는
   * 데는 지장이 없고, 마우스를 올리면 <title> 로 이름이 뜬다.
   *
   * 확대 배율에 따라 글자 크기가 달라지므로 확대가 끝난 뒤에 재야 한다.
   */
  /**
   * 이름을 놓을 수 있는 것만 놓는다.
   *
   * 조건 셋을 다 만족해야 한다 — 글자가 그 도형 **안**에 들어가고, 화면 **안**에
   * 들어가고, 다른 이름과 겹치지 않는다. 하나라도 어기면 숨긴다. 반쯤 잘리거나
   * 옆 구로 삐져나간 이름은 없느니만 못하다.
   *
   * 확대 상태면 동 이름, 전체 보기면 구 이름을 배치한다. 둘이 같이 뜨는 일은 없다.
   */
  // 이름을 한 줄로 쓸 수 없을 때 나눌 자리. "한강로3가" -> ["한강로", "3가"].
  // 서울 법정동에서 긴 이름은 대부분 숫자+가 로 끝나고, 거기가 자연스러운 경계다.
  // 그 꼴이 아니면 나누지 않는다 — "이태원동" 을 "이태"/"원동" 으로 쪼개면 읽히지 않는다.
  const SPLIT = /^(.+?)(\d+가)$/;

  function setLabel(text, name, scale, twoLine) {
    text.style.setProperty("--label-scale", String(scale));
    const parts = twoLine ? SPLIT.exec(name) : null;
    if (!parts) {
      text.textContent = name;
      return Boolean(!twoLine);
    }
    const x = text.getAttribute("x");
    text.textContent = "";
    [parts[1], parts[2]].forEach((line, i) => {
      const span = document.createElementNS(SVG_NS, "tspan");
      span.setAttribute("x", x);
      span.setAttribute("dy", i === 0 ? "-0.55em" : "1.1em");
      span.textContent = line;
      text.append(span);
    });
    return true;
  }

  /**
   * 이름을 놓을 수 있는 것만 놓는다.
   *
   * 조건 셋을 다 만족해야 한다 — 글자가 그 도형 **안**에 들어가고, 화면 **안**에
   * 들어가고, 다른 이름과 겹치지 않는다. 하나라도 어기면 숨긴다. 반쯤 잘리거나
   * 옆 구로 삐져나간 이름은 없느니만 못하다.
   *
   * 다만 한 번 재보고 바로 포기하지는 않는다. 작은 동이 많아서 그렇게 하면 이름이
   * 거의 안 남는다. 조금 줄여 보고, 숫자+가 로 끝나는 이름은 두 줄로 나눠 보고,
   * 그래도 안 되면 그때 숨긴다.
   *
   * 확대 상태면 동 이름, 전체 보기면 구 이름을 배치한다. 둘이 같이 뜨는 일은 없다.
   */
  function placeLabels() {
    const source = zoom.gu ? [...dongLayer.children] : [...svg.querySelectorAll(".gu")];
    const groups = source
      .map((g) => {
        const path = g.querySelector("path");
        return { path, text: g.querySelector("text"), box: path.getBBox() };
      })
      .filter((it) => it.text && it.path)
      .sort((a, b) => b.box.width * b.box.height - a.box.width * a.box.height);

    const overlaps = (a, b) =>
      a.x < b.x + b.width && b.x < a.x + a.width && a.y < b.y + b.height && b.y < a.y + a.height;

    // 글자 상자는 실제 잉크보다 크다 — 위아래로 글자가 닿지 않는 여백(어센더·디센더)
    // 까지 들어 있다. 그 여백까지 도형 안에 넣으라고 하면 멀쩡히 들어갈 이름이 탈락한다.
    // 높이는 4분의 3, 너비는 조금만 줄여서 눈에 보이는 크기로 잰다.
    const ink = (box) => ({
      x: box.x + box.width * 0.02,
      y: box.y + box.height * 0.125,
      width: box.width * 0.96,
      height: box.height * 0.75,
    });

    // 글자 상자의 네 귀퉁이가 전부 그 동 **도형 안**에 있는지 본다. 상자끼리만
    // 비교하면 L 자나 길쭉한 동에서 글자가 경계 밖으로 나간다.
    const fitsInShape = (path, label) => {
      if (typeof path.isPointInFill !== "function") {
        // 아주 오래된 브라우저. 상자 비교로 물러선다.
        const box = path.getBBox();
        return (
          label.x >= box.x &&
          label.x + label.width <= box.x + box.width &&
          label.y >= box.y &&
          label.y + label.height <= box.y + box.height
        );
      }
      const xs = [label.x, label.x + label.width];
      const ys = [label.y, label.y + label.height];
      return xs.every((px) => ys.every((py) => path.isPointInFill(new DOMPoint(px, py))));
    };

    // 보이는 범위. 도형 안에 들어가도 그 도형이 화면 밖으로 걸쳐 있으면 글자가
    // 잘린다 ("용답동" 이 "용..." 으로). 반쯤 잘린 이름은 없느니만 못하다.
    const view = svg.viewBox.baseVal;
    const insideView = (label) =>
      label.x >= view.x &&
      label.x + label.width <= view.x + view.width &&
      label.y >= view.y &&
      label.y + label.height <= view.y + view.height;

    // 큰 것부터 원래 크기로 시도하고, 작은 것일수록 줄이거나 나눠 가며 자리를 찾는다.
    const ATTEMPTS = [
      [1, false],
      [1, true],
      [0.85, false],
      [0.85, true],
      [0.72, false],
      [0.72, true],
    ];

    const placed = [];
    for (const { path, text } of groups) {
      const name = text.dataset.name ?? text.textContent;
      text.dataset.name = name;
      text.style.display = ""; // 다시 잴 수 있게 먼저 되돌린다

      let fitted = null;
      for (const [scale, twoLine] of ATTEMPTS) {
        if (!setLabel(text, name, scale, twoLine)) continue; // 나눌 수 없는 이름
        const label = ink(text.getBBox());
        if (insideView(label) && fitsInShape(path, label) && !placed.some((p) => overlaps(label, p))) {
          fitted = label;
          break;
        }
      }

      if (fitted) placed.push(fitted);
      else {
        setLabel(text, name, 1, false);
        text.style.display = "none";
      }
    }
  }

  /** 고른 구를 칠한다. 확대 여부와는 별개다 — 전체 지도에서도 어디를 골랐는지 보여야 한다. */
  function paint() {
    for (const [name, group] of groups) {
      // 확대해도 이웃 구는 그대로 둔다. 서울 어디쯤인지가 같이 보여야 지도답다.
      // 배경으로 물러나게 하는 건 CSS 의 .zoomed .gu:not(.selected) 쪽이다.
      group.classList.toggle("selected", name === select.value);
    }
    for (const group of dongLayer.children) {
      group.classList.toggle("selected", group.dataset.dong === dongSelect.value);
    }
  }

  // 구를 빠르게 연달아 누르면 늦게 온 응답이 먼저 온 것을 덮어쓸 수 있다.
  let drawToken = 0;

  /**
   * 지금 확대한 구의 법정동을 그린다. 어느 동을 고를 수 있는지는 dongSelect 의
   * option 이 이미 알고 있다 (app.js 가 API 응답으로 채운다). 따로 받아오지 않는다.
   */
  async function drawDongs(district) {
    const token = ++drawToken;
    if (!district) {
      dongLayer.replaceChildren();
      return;
    }

    const geo = await loadDongGeo();
    if (token !== drawToken) return; // 그 사이 다른 구로 넘어갔다

    const selectable = new Set(
      [...dongSelect.options].map((o) => o.value).filter(Boolean),
    );
    // 동도 그 구의 색을 쓴다. 고른 동을 칠할 때 지도와 같은 계열로 보이게 하려는 것.
    dongLayer.style.setProperty("--gu-h", DISTRICT_HUE[district] ?? 0);

    const all = geo[district] ?? [];
    const usable = all.filter((d) => selectable.has(d.name));
    const empty = all.filter((d) => !selectable.has(d.name));

    // 빈 영역을 먼저 깔아야 고를 수 있는 동이 그 위에 올라온다.
    dongLayer.replaceChildren(
      ...(empty.length ? [createEmptyArea(empty)] : []),
      ...usable.map(createDong),
    );
    paint();
    // 동 도형이 이제야 생겼으므로, 동까지 들어가 있는 상태면 다시 맞춘다.
    if (zoom.dong) applyZoom();
    else placeLabels();
  }

  /**
   * 지금 어디까지 들어가 있는지. 서울 전체 → 자치구 → 법정동 세 단계다.
   * 선택값(select)과는 따로 둔다. 전체 보기로 나와도 고른 구는 그대로여야 하니까.
   */
  let zoom = { gu: null, dong: null };

  /**
   * 되돌아가기 단추. 어느 단계에 있든 한 번에 서울 전체로 나간다.
   *
   * 동 → 구 → 서울로 한 단계씩 올라가게 해 봤더니, 중간의 '구' 단계에서 할 수 있는
   * 일이 다른 동을 고르는 것뿐인데 그건 확대한 상태에서도 된다. 단계만 하나 늘고
   * 쓸모가 없어서 없앴다.
   */
  function updateReset() {
    reset.hidden = !zoom.gu;
    reset.textContent = "← 서울 전체";
  }

  /** zoom 상태대로 화면을 옮긴다. */
  function applyZoom() {
    const gu = zoom.gu ? groups.get(zoom.gu) : null;
    svg.classList.toggle("zoomed", Boolean(gu));
    // zoomed 클래스가 바뀌면 칠도 따라 바뀌어야 한다 (이웃 구를 배경으로 물리고,
    // 고른 구는 동이 얹힐 수 있게 연하게 깐다).
    paint();
    updateReset();

    let target = FULL_VIEW.slice();
    if (zoom.dong) {
      const el = dongLayer.querySelector(`[data-dong="${CSS.escape(zoom.dong)}"] path`);
      if (el) target = frameFor(el.getBBox(), PADDING_DONG);
      else if (gu) target = frameFor(gu.querySelector("path").getBBox(), PADDING_DISTRICT);
    } else if (gu) {
      target = frameFor(gu.querySelector("path").getBBox(), PADDING_DISTRICT);
    }
    moveTo(target, placeLabels);
  }

  /** 한 구로 확대하거나(name), 서울 전체로 되돌린다(null). 선택은 건드리지 않는다. */
  function zoomTo(name) {
    zoom = { gu: name || null, dong: null };
    applyZoom();
    drawDongs(zoom.gu);
  }

  /** 고른 동으로 한 단계 더 들어간다. 동 도형이 이미 그려져 있어야 한다. */
  function zoomToDong(name) {
    zoom = { ...zoom, dong: name || null };
    applyZoom();
  }

  svg.addEventListener("click", (event) => {
    // 확대한 상태에서는 동이 구보다 위에 있다. 동을 먼저 본다.
    const dong = event.target.closest(".dong");
    if (dong) {
      const name = dong.dataset.dong;
      if (dongSelect.value !== name) {
        dongSelect.value = name;
        dongSelect.dispatchEvent(new Event("change", { bubbles: true }));
      }
      paint();
      zoomToDong(name); // 들어가면 이웃 동 이름까지 읽힌다
      return;
    }

    const group = event.target.closest(".gu");
    if (!group) return;
    const name = group.dataset.district;

    // 이미 고른 구를 다시 누르면 확대만 한다. change 를 또 쏘면 동·단지 목록을
    // 다시 받아 오면서 골라 둔 단지가 풀린다.
    if (select.value === name) {
      zoomTo(name);
      return;
    }

    select.value = name;
    // 값을 코드로 바꾸면 change 가 자동으로 나지 않으므로 직접 알린다.
    select.dispatchEvent(new Event("change", { bubbles: true }));
  });

  // 어디에 있든 서울 전체로. 선택값은 건드리지 않는다. 여기서 선택까지 풀면
  // 동·단지·준공연도가 같이 날아간다.
  reset.addEventListener("click", () => zoomTo(null));

  select.addEventListener("change", () => {
    paint();
    zoomTo(select.value || null);
  });

  // 목록에서 동을 골라도 지도가 따라가야 한다. 지도로 고른 경우는 이미 옮겨 놨고,
  // zoomToDong 이 같은 값이면 하는 일이 없다.
  dongSelect.addEventListener("change", () => {
    paint();
    if (zoom.gu) zoomToDong(dongSelect.value || null);
  });

  container.replaceChildren(svg, reset);
  paint();
  zoomTo(select.value || null);
  // 처음 그릴 때는 zoomTo 가 화면을 옮기지 않아 placeLabels 가 돌지 않는다.
  // DOM 에 붙은 뒤라야 글자 크기를 잴 수 있으므로 여기서 한 번 부른다.
  placeLabels();

  // 동 목록은 API 응답이라 늦게 온다. app.js 가 채운 뒤 이걸 불러서 다시 맞춘다.
  return { syncDongs: () => drawDongs(select.value || null) };
}
