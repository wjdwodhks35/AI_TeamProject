// 화면 동작: 입력 수집 → API 호출 → 결과/오류 표시.

import {
  ApiError,
  SEOUL_DISTRICTS,
  forecastPrice,
  getDefaults,
  getLocations,
  getRecentTransactions,
  searchComplexes,
  getRegulation,
  predictAnomaly,
  predictPrice,
} from "./api.js";
import { setupDistrictMap } from "./map.js";
import {
  mockPredictAnomaly,
  mockPredictPrice,
  mockForecast,
} from "./mock.js";

const $ = (id) => document.getElementById(id);

let useMock = false;

/** 현재 자치구의 동·단지 목록. 자치구를 바꿀 때마다 한 번 받아 둔다. */
let locations = null;

/**
 * 지금 고른 단지. 목록을 다시 그려도(동 변경·검색) 이 값으로 선택을 되살린다.
 * select 의 value 만 믿으면, 검색어가 하나도 안 맞는 순간 목록이 비면서 고른
 * 단지가 조용히 풀린다. 단지가 빠지면 평균오차가 1.08억 -> 4.16억이라 그냥
 * 넘길 수 없다.
 */
let selectedComplex = null;

/** 자치구를 고르고 나서의 단지 안내문. 검색 상태를 띄웠다가 되돌릴 때 쓴다. */
let complexHintBase = "";

/** 지도 핸들. 동 목록을 받아온 뒤 지도에 어느 동을 고를 수 있는지 알려주려고 들고 있다. */
let districtMap = null;

/** 시세 기준이 되는 마지막 달 (YYYY-MM). 이 달 이후 계약일은 모두 이 시점 시세로 계산된다. */
let marketLastMonth = null;

/**
 * 배포본의 MAPE. 오차 범위는 이 비율로 잡는다. 큰 숫자 하나만 띄우면 그 값이
 * 만원 단위까지 맞는 것처럼 보이므로 범위를 같이 보여준다.
 * **모델을 다시 학습하면 이 값도 고쳐야 한다.**
 *
 * MAE 를 그대로 쓰면 안 된다. 그건 **싼 아파트까지 섞은 전체 평균**이고
 * (test 가격대 5분위 평균 4.3 / 6.9 / 9.3 / … / 26억), 로그 가격으로 학습해서
 * 오차가 가격에 비례한다. 24억짜리에 ±1.08억을 붙이면 실제보다 작게 말하는
 * 것이고, 4억짜리에 붙이면 터무니없이 크게 말하는 것이다. 비율로 잡아야 양쪽이
 * 맞는다.
 *
 * **서빙 경로** 값을 쓴다 (docs/MODEL_PLAN.md §1.4 전체 행, MAE 1.08억 / MAPE
 * 8.5%). 학습 로그의 0.95억 / 7.7% 가 아니다 — 그건 조회표가 바로 직전 달까지
 * 있을 때의 값이고, 운영에서는 몇 달 묵은 채로 답한다.
 *
 * 조회표 시차가 1~2달이면 6.2% 까지 내려간다 (같은 문서 §1.4). 지금 8.5% 인 것은
 * 시차 중앙값이 4달이기 때문이고, 국토부 데이터를 최근까지 받아 다시 학습하면
 * 줄어든다.
 */
const MODEL_MAPE = 0.085;

// 단지를 고르기 전 범위 안내. 입력칸의 min/max 가 이미 막아 주므로 비워 둔다.
const AREA_HINT = "";
const FLOOR_HINT = "";
const FLOOR_LIMIT = { min: -5, max: 100 };

// ---------------------------------------------------------------- 숫자 표시

/** 2350000000 → "23억 5,000만원" */
function formatKrw(value) {
  if (value === null || value === undefined) return "-";
  const n = Math.round(Number(value));
  if (!Number.isFinite(n)) return "-";

  const sign = n < 0 ? "-" : "";
  const abs = Math.abs(n);
  const eok = Math.floor(abs / 100_000_000);
  const manwon = Math.floor((abs % 100_000_000) / 10_000);

  const parts = [];
  if (eok) parts.push(`${eok.toLocaleString("ko-KR")}억`);
  if (manwon) parts.push(`${manwon.toLocaleString("ko-KR")}만`);
  if (parts.length === 0) return `${sign}${abs.toLocaleString("ko-KR")}원`;
  return `${sign}${parts.join(" ")}원`;
}

/**
 * 축 눈금용 짧은 표기. 2250000000 → "22.5억"
 *
 * formatKrw 를 그대로 쓰면 "22억 5,000만원" 이 되는데, 축 라벨 자리(left 56px)에
 * 안 들어가서 왼쪽이 잘린다. 잘리고 나면 "5,000만원" 만 남아서, 22.5억 눈금이
 * 5,000만원으로 읽힌다 — 축 전체를 잘못 읽게 만드는 종류의 오류다. 눈금 간격은
 * 2.5억·0.25억처럼 반 단위로도 떨어지므로 소수 두 자리까지 두고 뒤의 0 은 버린다.
 */
function formatAxisKrw(value) {
  const n = Number(value);
  if (!Number.isFinite(n)) return "";
  if (Math.abs(n) >= 100_000_000) {
    return `${Number((n / 100_000_000).toFixed(2)).toLocaleString("ko-KR")}억`;
  }
  return `${Number((n / 10_000).toFixed(0)).toLocaleString("ko-KR")}만`;
}

function formatWon(value) {
  if (value === null || value === undefined) return "-";
  const n = Number(value);
  if (!Number.isFinite(n)) return "-";
  return `${Math.round(n).toLocaleString("ko-KR")}원`;
}

// 소수점 둘째 자리까지 보여줄 일이 없다. -25.17% 보다 -25.2% 가 읽힌다.
function formatPct(value, digits = 1) {
  if (value === null || value === undefined) return "-";
  const n = Number(value);
  if (!Number.isFinite(n)) return "-";
  return `${n.toFixed(digits)}%`;
}

// ---------------------------------------------------------------- 입력 수집

/** 값이 비어 있으면 undefined 를 돌려준다 (선택 항목은 아예 보내지 않기 위해). */
function numberOrUndefined(input) {
  const raw = input.value.trim();
  if (raw === "") return undefined;
  const n = Number(raw);
  return Number.isFinite(n) ? n : NaN;
}

// 거래가격은 '9억 2,500만원' 처럼 **억 칸과 만원 칸**으로 나눠 받는다.
// 한 칸에 원 단위로 받으면 25억을 넣을 때 0 을 아홉 개 세야 하고, 천만원 단위로
// 받으면 쓰는 사람이 92.5 를 암산해야 한다. 나눠 받으면 둘 다 없어진다.
const EOK = 100_000_000;
const MANWON = 10_000;

// 넣을 수 있는 범위. 서울 실거래(257,655건) 최저 5,400만원, 최고 290억이므로 양쪽에
// 여유를 둔 값이다. 범위를 벗어난 값은 기준가 대비 격차가 의미를 잃어서 판정이
// 엉뚱해진다. 서버도 같은 범위로 막는다 (MIN/MAX_QUERY_PRICE_KRW).
const PRICE_MIN_KRW = 10_000_000; // 1,000만원
const PRICE_MAX_KRW = 50_000_000_000; // 500억원

// 만원 칸은 9999 까지. 전에는 1억이 넘어도 말 없이 더해서 1억 2,000만원으로 쳤는데,
// 친 사람은 자기가 무엇을 넣었는지 알 수 없었다. 고쳐 주는 대신 규칙을 알려 준다.
const MAX_MANWON = 9_999;
const OVER_MANWON = Symbol("만원 칸 초과");

/**
 * 억 칸과 만원 칸을 합쳐 원으로 돌려준다.
 *
 * 둘 다 비면 undefined, 숫자가 아니면 NaN. 한쪽만 채우는 것은 허용한다
 * (25억 짜리는 만원 칸을 비워 두는 게 자연스럽다). 만원 칸에 1억이 넘는 값을
 * 넣어도 그냥 합친다 — 막기보다 더해 주는 쪽이 덜 당황스럽다.
 */
function readPriceKrw() {
  const eokRaw = $("price_eok").value.trim();
  const manRaw = $("price_manwon").value.trim();
  if (eokRaw === "" && manRaw === "") return undefined;
  const eok = eokRaw === "" ? 0 : Number(eokRaw);
  const man = manRaw === "" ? 0 : Number(manRaw);
  if (!Number.isFinite(eok) || !Number.isFinite(man)) return NaN;
  if (man > MAX_MANWON) return OVER_MANWON;
  return Math.round(eok * EOK + man * MANWON);
}

/** 범위를 벗어났으면 이유를, 괜찮으면 null 을 돌려준다. */
function priceRangeError(krw) {
  if (krw < PRICE_MIN_KRW) {
    return `${formatKrw(PRICE_MIN_KRW)} 이상으로 입력하세요. 서울 실거래 최저가는 5,400만원입니다.`;
  }
  if (krw > PRICE_MAX_KRW) {
    return `${formatKrw(PRICE_MAX_KRW)} 이하로 입력하세요. 서울 실거래 최고가는 290억입니다.`;
  }
  return null;
}

/**
 * 공통 거래 조건을 모은다.
 * 필수값 누락과 숫자 형식만 여기서 막고, 범위 검증은 서버(422)에 맡긴다.
 */
function collectFeatures() {
  const errors = {};
  const features = {};

  const district = $("district").value;
  if (!district) errors.district = "자치구를 선택하세요.";
  else features.district = district;

  // 단지는 서버 쪽에서는 선택 입력이지만 화면에서는 받고 넘어간다. 없이 보내면
  // 자치구 평균으로 떨어져서 평균오차가 1.08억 -> 4.16억이 되는데, 그건 '자치구+
  // 평형 중앙값 조회' 보다도 나쁘다. 쓸 수 없는 답을 내주느니 고르게 한다.
  const complexId = $("complex_id").value;
  const dong = $("dong").value;
  // 자치구가 비었으면 자치구 오류만 낸다. 둘 다 내면 "자치구를 선택하세요" 와
  // "자치구를 먼저 선택하세요" 가 같이 떠서 서로 다른 문제처럼 보였다.
  if (!complexId && district) errors.complex_id = "단지를 선택하세요.";
  else features.complex_id = complexId;
  if (dong) features.dong = dong;

  const contractDate = $("contract_date").value;
  if (!contractDate) errors.contract_date = "계약일을 입력하세요.";
  else features.contract_date = contractDate;

  const areaSelect = $("area_select");
  const area = areaSelect.hidden
    ? numberOrUndefined($("area_m2"))
    : areaSelect.value === ""
      ? undefined
      : Number(areaSelect.value);
  if (area === undefined) errors.area_m2 = "전용면적을 입력하세요.";
  else if (Number.isNaN(area)) errors.area_m2 = "숫자로 입력하세요.";
  else features.area_m2 = area;

  // 21층까지인 단지에 22층은 없다. 모델이 학습에서 본 적 없는 조합이 되므로
  // 그 단지의 실제 층 범위 안에서만 받는다.
  const floorInput = $("floor");
  const floor = numberOrUndefined(floorInput);
  const floorMin = Number(floorInput.min);
  const floorMax = Number(floorInput.max);
  if (floor === undefined) errors.floor = "층을 입력하세요.";
  else if (Number.isNaN(floor)) errors.floor = "숫자로 입력하세요.";
  else if (!Number.isInteger(floor)) errors.floor = "층은 정수로 입력하세요.";
  else if (floor < floorMin || floor > floorMax)
    errors.floor = `${floorMin} ~ ${floorMax}층 사이로 입력하세요.`;
  else features.floor = floor;

  const builtYear = numberOrUndefined($("built_year"));
  if (Number.isNaN(builtYear)) errors.built_year = "숫자로 입력하세요.";
  else if (builtYear !== undefined) features.built_year = builtYear;

  // 기준금리는 보내지 않는다. 규제와 같이 계약일만 있으면 정해지는 값이라
  // 서버가 이력에서 채운다 (GET /defaults?on= 이 같은 값을 보여준다).

  const directDeal = $("is_direct_deal").value;
  if (directDeal !== "") features.is_direct_deal = directDeal === "1";

  // 규제는 보내지 않는다. 자치구와 계약일만 있으면 정해지는 값이라 서버가
  // 고시 이력에서 직접 채운다 (GET /regulation/{자치구} 가 같은 값을 보여준다).

  return { features, errors };
}

// ---------------------------------------------------------------- 오류 표시

function clearFieldErrors() {
  document.querySelectorAll(".field-error").forEach((el) => {
    el.textContent = "";
  });
}

function showFieldErrors(errors) {
  for (const [field, message] of Object.entries(errors)) {
    const el = document.querySelector(`[data-error-for="${field}"]`);
    if (el) el.textContent = message;
  }
}

/** 422 응답의 issues 를 각 입력칸 아래로 옮긴다. */
function showIssues(issues) {
  const unmapped = [];
  for (const issue of issues) {
    const location = Array.isArray(issue.location) ? issue.location : [];
    const field = [...location].reverse().find((part) => typeof part === "string" && part !== "body");
    const el = field ? document.querySelector(`[data-error-for="${field}"]`) : null;
    if (el) el.textContent = issue.message ?? "입력값을 확인하세요.";
    else unmapped.push(`${location.join(".") || "요청"}: ${issue.message ?? ""}`);
  }
  return unmapped;
}

function renderError(container, error) {
  if (!(error instanceof ApiError)) {
    container.innerHTML = `<div class="box bad"><h3>알 수 없는 오류</h3><p>${escapeHtml(
      String(error?.message ?? error),
    )}</p></div>`;
    return;
  }

  let title = "요청 실패";
  let body = escapeHtml(error.message);

  switch (error.code) {
    case "NETWORK_ERROR":
      title = "서버에 연결할 수 없음";
      break;
    case "MODEL_NOT_READY":
      title = "모델 준비 중";
      // '개발용 가짜 응답' 토글은 화면에서 뺐으므로 그걸 켜라고 안내하면 안 된다.
      body = escapeHtml(error.message);
      break;
    case "VALIDATION_ERROR": {
      title = "입력값 확인 필요";
      const unmapped = showIssues(error.issues);
      body = escapeHtml(error.message);
      if (unmapped.length) {
        body += `<ul>${unmapped.map((m) => `<li>${escapeHtml(m)}</li>`).join("")}</ul>`;
      }
      break;
    }
    case "SCENARIO_NOT_SUPPORTED":
      title = "금리 시나리오를 계산할 수 없음";
      body = escapeHtml(error.message);
      break;
    case "INTERNAL_ERROR":
      title = "서버 처리 실패";
      body = escapeHtml(error.message);
      break;
    default:
      break;
  }

  // HTTP 상태·오류 코드·X-Request-ID 는 화면에서 뺐다. 보는 사람이 할 수 있는 일이
  // 없고, 무슨 일인지는 제목과 한 줄 설명으로 충분하다. 서버 로그에는 그대로 남는다.
  container.innerHTML = `<div class="box bad">
      <h3>${escapeHtml(title)}</h3>
      <p>${body}</p>
    </div>`;
}

function escapeHtml(value) {
  return String(value).replace(/[&<>"']/g, (c) => {
    return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c];
  });
}

/**
 * 서버 경고문은 API 사용자를 향해 쓰여 있어서 엔드포인트 이름과 필드명이 들어간다.
 * 화면에서는 이 페이지에서 할 수 있는 조작으로 바꿔 보여준다.
 * 원문은 api/main.py 의 NO_COMPLEX_WARNING 과 docs/API_CONTRACT.md 참고.
 */
function humanizeWarning(text) {
  if (text.includes("complex_id") && text.includes("지정하지 않아")) {
    return "단지를 고르지 않아 자치구 평균으로 추정했습니다. 옆의 '단지'에서 고르면 평균오차가 4.16억에서 1.08억으로 줄어듭니다.";
  }
  if (text.includes("찾지 못했습니다")) {
    return `${text} 목록에 있는 단지를 고르면 정확해집니다.`;
  }
  return text;
}

function warningList(warnings) {
  if (!Array.isArray(warnings) || warnings.length === 0) return "";
  return `<ul class="warnings">${warnings
    .map((w) => `<li>${escapeHtml(humanizeWarning(String(w)))}</li>`)
    .join("")}</ul>`;
}

function rows(pairs) {
  return `<table class="kv">${pairs
    .map(
      ([k, v]) =>
        `<tr><th>${escapeHtml(k)}</th><td>${escapeHtml(v)}</td></tr>`,
    )
    .join("")}</table>`;
}

// ---------------------------------------------------------------- 결과 표시

function renderPrice(container, data) {
  container.innerHTML = `<div class="box">
      <h3>예상 거래가격</h3>
      <p class="headline">${escapeHtml(formatKrw(data.predicted_price_krw))}</p>
      <p class="range">
        ${escapeHtml(formatKrw(data.predicted_price_krw * (1 - MODEL_MAPE)))}
        ~ ${escapeHtml(formatKrw(data.predicted_price_krw * (1 + MODEL_MAPE)))}
      </p>
      ${warningList(data.warnings)}
    </div>`;
}

function renderAnomaly(container, data) {
  // 규칙 판정을 앞에 둔다. 분류 모델은 레이블이 쓰는 기준가를 입력으로 받지 않아
  // 규칙을 복원하지 못한다 (test F1 규칙 0.429 vs 모델 0.194).
  const modelVerdict = data.is_suspicious ? "의심" : "의심 아님";
  const reasons = (data.rule_reasons ?? [])
    .map((r) => `<li>${escapeHtml(r)}</li>`)
    .join("");

  container.innerHTML = `<div class="box">
      <h3>이상거래 의심 판정</h3>
      <p class="headline">${escapeHtml(data.rule_label ?? modelVerdict)}</p>
      ${reasons ? `<ul class="reasons">${reasons}</ul>` : ""}
      ${rows([
        ["기준가격", data.reference_price_krw === null ? "없음 (가격 모델 미준비)" : formatKrw(data.reference_price_krw)],
        ["기준가격 대비", data.price_gap_pct === null ? "-" : formatPct(data.price_gap_pct)],
      ])}
      ${warningList(data.warnings)}
    </div>`;
}

/**
 * 금리 반응 곡선. 두 값만 비교하면 매끄러운 반응으로 오해하는데, 실제로는 분기 몇 개가
 * 만든 계단이다. 관측 범위 전체를 그려서 그 사실을 그대로 보여준다.
 */
// ---------------------------------------------------------------- 실행

// ---------------------------------------------------------------- 전망 그래프

const CHART = {
  w: 640,
  h: 240,
  left: 56,
  // 오른쪽 끝 가격 라벨은 안쪽으로 붙지만, 금리 선 양 끝에 '0.5%' 같은 라벨을
  // 바깥에 다는 자리가 필요하다.
  right: 40,
  top: 16,
  bottom: 28,
  line: "#1f1f1f",
  // 음영은 아주 옅게. y축이 밴드에 맞춰 줄어들기 때문에 구간을 좁혀도 밴드는 늘
  // 그림의 대부분을 덮는다. 진하게 칠하면 그 덩어리가 주인공이 되어 정작 읽어야 할
  // 선이 묻힌다. 색만으로는 못 읽으므로 양 끝 값을 적고 아래에 표를 같이 둔다.
  band: "#e3e5e8",
  grid: "#e6e6e6",
};

/** 가격 축 눈금을 읽기 좋은 간격으로 고른다. */
function ticks(min, max, count = 4) {
  const raw = (max - min) / count;
  const magnitude = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * magnitude).find((v) => v >= raw) ?? raw;
  const out = [];
  for (let v = Math.ceil(min / step) * step; v <= max; v += step) out.push(v);
  return out;
}

/**
 * 전망 밴드 차트. 현재 금리 선 + 50% 구간 음영 + 금리별 경로.
 *
 * 구간 음영은 대비가 아주 낮다. 색만으로는 못 읽으므로 양 끝 값을 직접 적고 아래에
 * 표를 같이 둔다 (색에 의존하지 않는 경로).
 *
 * 금리 선은 가늘게 깔고 현재 금리만 굵게 둔다. 0.5~2.5% 선들은 서로 0.3% 안쪽이라
 * 겹쳐 보이는데, 그게 사실이라 억지로 떼어놓지 않는다. 오른쪽 끝 라벨은 맨 위·맨
 * 아래·현재만 적는다 — 7개를 다 적으면 글자가 겹쳐서 하나도 못 읽는다.
 */
function bandChart(points, rateLines = [], active = null) {
  const { w, h, left, right, top, bottom } = CHART;
  const innerW = w - left - right;
  const innerH = h - top - bottom;

  // 음영은 50% 구간이다. 80% 는 꼬리까지 덮느라 21억짜리에 ±4억이 붙는데, 그러면
  // 읽는 사람이 폭만 보고 그래프를 덮어 버린다. 50% 는 ±2억이라 읽을 수 있고
  // "거래 절반이 이 안" 이라는 뜻도 바로 통한다. 80% 값은 응답에 그대로 있다.
  const lows = points.map((p) => p.inner_low_krw);
  const highs = points.map((p) => p.inner_high_krw);
  const linePrices = rateLines.flatMap((l) => l.prices_krw);
  const min = Math.min(...lows, ...linePrices);
  const max = Math.max(...highs, ...linePrices);
  const pad = (max - min) * 0.08 || 1;
  const lo = min - pad;
  const hi = max + pad;

  const x = (i) => left + (points.length === 1 ? innerW / 2 : (i * innerW) / (points.length - 1));
  const y = (v) => top + innerH - ((v - lo) / (hi - lo)) * innerH;

  const area =
    points.map((p, i) => `${i ? "L" : "M"}${x(i).toFixed(1)},${y(p.inner_high_krw).toFixed(1)}`).join("") +
    // 상한을 왼쪽에서 오른쪽으로 그린 뒤, 하한을 오른쪽에서 왼쪽으로 되짚어 닫는다.
    // 마지막 하한점을 빠뜨리면 오른쪽 끝이 어긋난다.
    points
      .map((_, i) => {
        const j = points.length - 1 - i;
        return `L${x(j).toFixed(1)},${y(points[j].inner_low_krw).toFixed(1)}`;
      })
      .join("") +
    "Z";
  const line = points
    .map((p, i) => `${i ? "L" : "M"}${x(i).toFixed(1)},${y(p.predicted_price_krw).toFixed(1)}`)
    .join("");

  const gridLines = ticks(lo, hi)
    .map(
      (v) =>
        `<line x1="${left}" x2="${w - right}" y1="${y(v).toFixed(1)}" y2="${y(v).toFixed(1)}" stroke="${CHART.grid}"/>` +
        `<text x="${left - 8}" y="${(y(v) + 4).toFixed(1)}" text-anchor="end" class="axis">${escapeHtml(formatAxisKrw(v))}</text>`,
    )
    .join("");

  const monthLabel = (i) =>
    `<text x="${x(i).toFixed(1)}" y="${h - 8}" text-anchor="${i === 0 ? "start" : "end"}" class="axis">${escapeHtml(points[i].month)}</text>`;

  const endLabels = [0, points.length - 1]
    .map((i) => {
      const p = points[i];
      return (
        `<circle cx="${x(i).toFixed(1)}" cy="${y(p.predicted_price_krw).toFixed(1)}" r="4" fill="${CHART.line}"/>` +
        `<text x="${x(i).toFixed(1)}" y="${(y(p.predicted_price_krw) - 10).toFixed(1)}" ` +
        `text-anchor="${i === 0 ? "start" : "end"}" class="point-label">${escapeHtml(formatKrw(p.predicted_price_krw))}</text>`
      );
    })
    .join("");

  // 금리별 경로. 고른 금리는 아래 굵은 선이 따로 그리므로 여기서는 뺀다.
  const others = rateLines.filter((l) => l !== active);
  const ratePaths = others
    .map((l) => {
      const d = l.prices_krw
        .map((v, i) => `${i ? "L" : "M"}${x(i).toFixed(1)},${y(v).toFixed(1)}`)
        .join("");
      return (
        `<path d="${d}" fill="none" stroke="${CHART.line}" stroke-width="1" opacity="0.35">` +
        `<title>기준금리 ${l.base_rate.toFixed(1)}% 유지</title></path>`
      );
    })
    .join("");

  // 회색 선 여섯 개가 똑같이 생겨서, 금리가 오르면 가격이 어느 쪽으로 가는지 읽을
  // 수가 없었다. 호버하면 <title> 이 뜨지만 1px 선이라 맞추기 어렵고 터치에서는
  // 아예 안 된다. 양 끝 금리만 선 끝에 적으면 방향을 바로 읽을 수 있다. 가운데
  // 선들까지 적으면 서로 겹친다.
  const sorted = [...rateLines].sort((a, b) => a.base_rate - b.base_rate);
  const edges = sorted.length > 1 ? [sorted[0], sorted[sorted.length - 1]] : [];
  const rateEndLabels = edges
    .map((l) => {
      const last = l.prices_krw[l.prices_krw.length - 1];
      return (
        `<text x="${(w - CHART.right + 5).toFixed(1)}" y="${(y(last) + 4).toFixed(1)}" ` +
        `text-anchor="start" class="rate-end">${l.base_rate.toFixed(1)}%</text>`
      );
    })
    .join("");

  const hover = points
    .map(
      (p, i) =>
        `<g class="hit"><rect x="${(x(i) - innerW / points.length / 2).toFixed(1)}" y="${top}" ` +
        `width="${(innerW / points.length).toFixed(1)}" height="${innerH}" fill="transparent"/>` +
        `<line x1="${x(i).toFixed(1)}" x2="${x(i).toFixed(1)}" y1="${top}" y2="${top + innerH}" stroke="${CHART.line}" stroke-dasharray="2 2"/>` +
        `<title>${escapeHtml(p.month)} · ${escapeHtml(formatKrw(p.predicted_price_krw))} ` +
        `(${escapeHtml(formatKrw(p.inner_low_krw))} ~ ${escapeHtml(formatKrw(p.inner_high_krw))})</title></g>`,
    )
    .join("");

  return (
    `<svg class="chart" viewBox="0 0 ${w} ${h}" role="img" ` +
    `aria-label="향후 ${points.length}개월 예상 거래가격과 범위">` +
    `${gridLines}<path d="${area}" fill="${CHART.band}" opacity="0.55"/>` +
    `${ratePaths}` +
    `<path d="${line}" fill="none" stroke="${CHART.line}" stroke-width="2"/>` +
    `${endLabels}${rateEndLabels}${monthLabel(0)}${monthLabel(points.length - 1)}${hover}</svg>`
  );
}

function forecastTable(points, open = false) {
  const body = points
    .map(
      (p) =>
        `<tr><td>${escapeHtml(p.month)}</td><td>${escapeHtml(formatKrw(p.predicted_price_krw))}</td>` +
        `<td>${escapeHtml(formatKrw(p.inner_low_krw))} ~ ${escapeHtml(formatKrw(p.inner_high_krw))}</td></tr>`,
    )
    .join("");
  return (
    `<details class="table-view"${open ? " open" : ""}><summary>숫자로 보기</summary>` +
    `<table><thead><tr><th>달</th><th>예상</th><th>범위</th></tr></thead>` +
    `<tbody>${body}</tbody></table></details>`
  );
}

/**
 * 고른 금리의 경로를 '본선' 으로 바꾼 점들.
 *
 * 구간의 상대 폭은 금리와 무관하다 (같은 산포에서 나온다). 그래서 선만 옮기고
 * 위아래를 같은 비율로 끌고 간다 — "금리가 이 값으로 유지된다면" 이라는 조건부
 * 전망이고, 조건이 바뀌어도 모델의 불확실성 자체는 그대로다.
 */
function pointsFor(points, active) {
  if (!active) return points;
  return points.map((p, i) => {
    const value = active.prices_krw[i];
    if (!value) return p;
    const k = value / p.predicted_price_krw;
    return {
      ...p,
      predicted_price_krw: value,
      inner_low_krw: p.inner_low_krw * k,
      inner_high_krw: p.inner_high_krw * k,
      low_krw: p.low_krw * k,
      high_krw: p.high_krw * k,
    };
  });
}

/** 금리 고르는 단추들. 설명 문장 대신 이게 범례 노릇을 한다. */
function ratePicker(lines, active) {
  if (lines.length < 2) return "";
  const chips = lines
    .map((l) => {
      const on = l === active;
      return (
        `<button type="button" class="chip" data-rate="${l.base_rate}" aria-pressed="${on}"` +
        `${l.is_current ? ' data-current="1" title="현재 기준금리"' : ""}>` +
        `${l.base_rate.toFixed(1)}%</button>`
      );
    })
    .join("");
  return `<div class="rate-pick" role="group" aria-label="기준금리"><span>기준금리</span>${chips}</div>`;
}

function renderForecast(container, data, activeRate = null, open = false) {
  const points = data.points ?? [];
  if (points.length === 0) {
    container.innerHTML = `<div class="box bad"><h3>전망 없음</h3><p>예측 결과가 비어 있습니다.</p></div>`;
    return;
  }
  const lines = data.rate_lines ?? [];
  const active =
    lines.find((l) => (activeRate === null ? l.is_current : l.base_rate === activeRate)) ?? null;
  const view = pointsFor(points, active);
  const last = view[view.length - 1];

  container.innerHTML = `<div class="box">
      <h3>향후 ${view.length}개월 예상 거래가격</h3>
      ${bandChart(view, lines, active)}
      ${ratePicker(lines, active)}
      ${rows([
        [`${escapeHtml(last.month)} 예상`, formatKrw(last.predicted_price_krw)],
        [
          `${escapeHtml(last.month)} 범위`,
          `${formatKrw(last.inner_low_krw)} ~ ${formatKrw(last.inner_high_krw)}`,
        ],
      ])}
      ${forecastTable(view, open)}
      ${warningList(data.warnings)}
    </div>`;

  // 단추를 누르면 그 금리의 경로를 본선으로 다시 그린다. innerHTML 을 통째로
  // 갈아 끼우므로 리스너도 매번 새로 단다.
  container.querySelector(".rate-pick")?.addEventListener("click", (event) => {
    const chip = event.target.closest("button[data-rate]");
    // 표를 펼쳐 둔 채로 금리를 바꾸면 펼친 상태 그대로 둔다. 숫자를 비교하려고
    // 연 건데 다시 그릴 때마다 접히면 매번 다시 열어야 한다.
    const wasOpen = container.querySelector("details.table-view")?.open ?? false;
    if (chip) renderForecast(container, data, Number(chip.dataset.rate), wasOpen);
  });
}


const RUNNERS = {
  price: {
    container: () => $("result-price"),
    async run(features) {
      return useMock ? mockPredictPrice(features) : predictPrice(features);
    },
    render: renderPrice,
  },
  anomaly: {
    container: () => $("result-anomaly"),
    extra() {
      const krw = readPriceKrw();
      if (krw === undefined) return { errors: { price_krw: "실제 거래가격을 입력하세요." } };
      // 아래 경우는 칸 바로 밑 안내문이 이미 빨갛게 같은 말을 하고 있다. 필드오류에
      // 또 적으면 같은 문구가 두 번 뜬다. 실행은 막되(키가 있으면 막힌다) 문구는
      // 비워 둔다.
      if (Number.isNaN(krw) || krw === OVER_MANWON || priceRangeError(krw)) {
        return { errors: { price_krw: "" } };
      }
      return { value: krw };
    },
    async run(features, priceKrw) {
      return useMock
        ? mockPredictAnomaly(features, priceKrw)
        : predictAnomaly(features, priceKrw);
    },
    render: renderAnomaly,
  },
  forecast: {
    container: () => $("result-forecast"),
    extra() {
      return { value: Number($("forecast_months").value) };
    },
    async run(features, months) {
      return useMock ? mockForecast(features, months) : forecastPrice(features, months);
    },
    render: renderForecast,
  },
};

async function handleRun(name, button) {
  const runner = RUNNERS[name];
  const container = runner.container();

  clearFieldErrors();
  container.innerHTML = "";

  const { features, errors } = collectFeatures();
  let extraValue;
  if (runner.extra) {
    const extra = runner.extra();
    if (extra.errors) Object.assign(errors, extra.errors);
    else extraValue = extra.value;
  }

  if (Object.keys(errors).length > 0) {
    showFieldErrors(errors);
    container.innerHTML = `<div class="box bad"><h3>입력값 확인 필요</h3><p>표시된 항목을 채운 뒤 다시 실행하세요.</p></div>`;
    scrollToFirstError(errors);
    return;
  }

  button.disabled = true;
  container.innerHTML = `<p class="hint">계산 중…</p>`;
  try {
    const data = await runner.run(features, extraValue);
    runner.render(container, data);
  } catch (error) {
    renderError(container, error);
  } finally {
    button.disabled = false;
  }
}

// ---------------------------------------------------------------- 초기화

function setupDistricts() {
  const select = $("district");
  select.innerHTML =
    `<option value="">선택하세요</option>` +
    SEOUL_DISTRICTS.map((d) => `<option value="${d}">${d}</option>`).join("");
}

// ---------------------------------------------------------------- 동·단지 선택

function setPlaceholder(select, text) {
  select.innerHTML = `<option value="">${escapeHtml(text)}</option>`;
  select.disabled = true;
}

/** 검색어 정규화: 공백을 지워 "래미안 원베일리" 로도 "래미안원베일리" 가 걸리게. */
function normalize(text) {
  return text.replace(/\s+/g, "").toLowerCase();
}

// ---------------------------------------------------------------- 단지 고르기
//
// 자치구에 따라 단지가 700개가 넘어서 펼침 목록만으로는 못 찾고, 검색칸을 따로 두면
// 한 가지를 고르는데 입력 상자가 둘이 된다. 그래서 **쳐서 거르는 목록** 하나로 둔다.
//
// 보이는 칸은 input 하나이고, 서버로 보내는 complex_id 는 숨은 칸에 들어간다.
// 그래서 collectFeatures 는 예전처럼 $("complex_id").value 만 보면 된다.

// 지금 목록에 떠 있는 단지들. 키보드 이동과 Enter 선택이 이 배열을 본다.
let comboItems = [];
// 활성 항목 (키보드로 짚고 있는 줄). -1 이면 없음.
let comboActive = -1;
// 사용자가 **친** 글자. input 의 value 와 다르다 — 고른 뒤에는 value 에 단지 이름이
// 들어가 있는데, 그걸 검색어로 쓰면 목록이 그 단지 하나로 좁아져 다른 걸 못 고른다.
let comboQuery = null;
// 지금 목록이 '서울 전체 검색' 결과인지. 고를 때 자치구부터 옮겨야 해서 구분한다.
let comboGlobal = false;

function comboEls() {
  return {
    input: $("complex_search"),
    toggle: $("complex-toggle"),
    list: $("complex-list"),
    hidden: $("complex_id"),
  };
}

function comboOpen() {
  return !comboEls().list.hidden;
}

function closeCombo() {
  const { input, list } = comboEls();
  list.hidden = true;
  list.innerHTML = "";
  input.setAttribute("aria-expanded", "false");
  input.removeAttribute("aria-activedescendant");
  comboActive = -1;
  comboQuery = null;
  // 치다 만 글자는 되돌린다. 안 그러면 칸에는 "래미안" 이 떠 있는데 실제로 선택된
  // 단지는 다른 것인 상태가 된다.
  input.value = selectedComplex ? selectedComplex.apartment_name : "";
}

function openCombo() {
  if (comboEls().input.disabled) return;
  fillComplexes($("dong").value);
}

/** 활성 줄을 바꾸고 화면 안으로 끌어온다. */
function setComboActive(index) {
  const { input, list } = comboEls();
  const rows = list.querySelectorAll("[role=option]");
  if (rows.length === 0) return;
  comboActive = ((index % rows.length) + rows.length) % rows.length;
  rows.forEach((row, i) => {
    const on = i === comboActive;
    row.classList.toggle("active", on);
    row.setAttribute("aria-selected", String(on));
    if (on) {
      input.setAttribute("aria-activedescendant", row.id);
      row.scrollIntoView({ block: "nearest" });
    }
  });
}

function chooseComplex(complex) {
  const { input, hidden } = comboEls();
  selectedComplex = complex;
  hidden.value = complex ? complex.complex_id : "";
  input.value = complex ? complex.apartment_name : "";
  closeCombo();
  applyComplex(complex);
}

/** 목록에서 한 줄을 골랐을 때. 전체 검색 결과면 자치구부터 옮겨야 한다. */
function pickComboItem(item) {
  if (comboGlobal) return chooseGlobalComplex(item);
  return chooseComplex(item);
}

/**
 * 서울 전체 검색에서 고른 단지. 자치구·동을 그 단지의 것으로 옮긴 뒤 고른다.
 *
 * 자치구를 바꾸면 `loadLocations` 가 단지 목록을 새로 받으면서 선택을 비우므로,
 * 단지를 고르는 것은 반드시 그 뒤여야 한다.
 */
async function chooseGlobalComplex(hit) {
  const district = $("district");
  district.value = hit.district;
  await loadLocations(hit.district);
  $("dong").value = hit.dong;
  const full = locations?.complexes.find((c) => c.complex_id === hit.complex_id);
  if (full) chooseComplex(full);
  fillComplexes(hit.dong);
  closeCombo();
}

/**
 * 단지 목록을 채운다. 동이 골라져 있으면 그 동만, 친 글자가 있으면 이름이 맞는 것만.
 *
 * **단지 이름 순으로 정렬한다.** 거래 많은 순으로 뒀더니 찾을 수가 없었다. 사용자는
 * 자기 단지 이름을 알고 들어오는데, 순서에 규칙이 없으면 수백 줄을 하나씩 훑어야 한다.
 *
 * 검색은 동 선택을 건너뛰는 지름길이라, 친 글자가 있으면 동 필터는 무시한다.
 */
function fillComplexes(dong) {
  const { input, list, hidden } = comboEls();
  const hint = $("complex-hint");
  if (!locations) return;
  comboGlobal = false;

  const raw = (comboQuery ?? "").trim();
  const query = normalize(raw);

  comboItems = locations.complexes
    .filter((c) => (query ? normalize(c.apartment_name).includes(query) : !dong || c.dong === dong))
    .slice()
    .sort((a, b) => a.apartment_name.localeCompare(b.apartment_name, "ko"));

  // 동이 정해져 있고 검색 중이 아니면 동 이름은 줄마다 되풀이하지 않는다.
  const showDong = Boolean(query) || !dong;

  list.innerHTML = comboItems.length
    ? comboItems
        .map(
          (c, i) =>
            `<li role="option" id="complex-opt-${i}" aria-selected="false"` +
            ` data-index="${i}"><span>${escapeHtml(c.apartment_name)}</span>` +
            (showDong ? `<span class="combo-sub">${escapeHtml(c.dong)}</span>` : "") +
            `</li>`,
        )
        .join("")
    : `<li class="combo-empty">${escapeHtml(query ? `'${raw}' 에 맞는 단지가 없습니다` : "해당 동에 단지가 없습니다")}</li>`;

  list.hidden = false;
  input.setAttribute("aria-expanded", "true");

  // 고른 단지가 목록에 있으면 거기서 시작한다. 없으면 첫 줄.
  const at = selectedComplex
    ? comboItems.findIndex((c) => c.complex_id === selectedComplex.complex_id)
    : -1;
  if (comboItems.length) setComboActive(at >= 0 ? at : 0);

  // 고른 단지가 지금 조건에 안 걸리면 선택을 푼다. 목록에 없는 단지가 선택된 채로
  // 남아 있으면 사용자는 풀린 줄도 모르고 엉뚱한 단지로 예측을 받는다.
  if (selectedComplex && at < 0 && !query) {
    selectedComplex = null;
    hidden.value = "";
    input.value = "";
    applyComplex(null);
  }

  hint.textContent = complexHintBase;
}

/**
 * 자치구를 고르기 전, 이름만으로 서울 전체에서 찾는다.
 *
 * 줄마다 자치구·동을 함께 적는다. 같은 이름의 다른 단지가 511개라, 이름만 보여주면
 * 어느 것을 고르는지 알 수 없다.
 */
let globalSeq = 0;

async function fillGlobal(raw) {
  const { input, list } = comboEls();
  const query = raw.trim();
  comboGlobal = true;

  if (query.length < 2) {
    comboItems = [];
    list.innerHTML = `<li class="combo-empty">두 글자 이상 치면 찾습니다</li>`;
    list.hidden = false;
    input.setAttribute("aria-expanded", "true");
    return;
  }

  // 치는 중에 응답이 뒤섞여 늦게 온 것이 덮어쓰지 않도록 순번을 센다.
  const seq = ++globalSeq;
  try {
    const data = await searchComplexes(query);
    if (seq !== globalSeq) return;
    comboItems = data.items;
  } catch {
    if (seq !== globalSeq) return;
    comboItems = [];
  }

  list.innerHTML = comboItems.length
    ? comboItems
        .map(
          (c, i) =>
            `<li role="option" id="complex-opt-${i}" aria-selected="false"` +
            ` data-index="${i}"><span>${escapeHtml(c.apartment_name)}</span>` +
            `<span class="combo-sub">${escapeHtml(c.district)} ${escapeHtml(c.dong)}</span></li>`,
        )
        .join("")
    : `<li class="combo-empty">${escapeHtml(`'${query}' 에 맞는 단지가 없습니다`)}</li>`;
  list.hidden = false;
  input.setAttribute("aria-expanded", "true");
  if (comboItems.length) setComboActive(0);
}

/** 자치구를 고르기 전이거나 목록을 못 받았을 때. */
function setComboPlaceholder(text, { enabled = false } = {}) {
  const { input, toggle, hidden } = comboEls();
  closeCombo();
  input.value = "";
  input.placeholder = text;
  input.disabled = !enabled;
  toggle.disabled = !enabled;
  hidden.value = "";
  comboItems = [];
}

/**
 * 단지를 고르면 그 단지에서 정해지는 값들을 같이 채운다.
 *
 * 지금은 준공연도 하나뿐이다. 면적·층은 같은 단지 안에서도 집마다 달라서 채울 수 없다.
 */
function applyComplex(complex) {
  if (complex?.dong) $("dong").value = complex.dong;

  // 준공연도는 단지가 정한다. 직접 고치게 두면 실제와 다른 값으로 예측이 나가는데,
  // 사용자는 그게 자기가 바꾼 값 때문인 줄 모른다.
  $("built_year").value = complex?.built_year ?? "";

  applyAreas(complex);
  applyFloorRange(complex);
}

/**
 * 전용면적을 고르는 칸으로 바꾼다.
 *
 * 아파트는 평형이 몇 개로 정해져 있다 (단지당 중앙값 2개). 자유 입력으로 두면
 * 그 단지에 없는 면적을 넣게 되고, 모델은 학습에서 본 적 없는 조합을 받는다.
 * 단지를 안 골랐으면 알 수 없으니 숫자 입력으로 되돌린다.
 */
function applyAreas(complex) {
  const select = $("area_select");
  const input = $("area_m2");
  const hint = $("area-hint");
  const areas = complex?.areas ?? [];

  if (areas.length === 0) {
    select.hidden = true;
    input.hidden = false;
    hint.textContent = AREA_HINT;
    return;
  }

  // 이미 고른 면적이 새 단지에도 있으면 유지하고, 아니면 **거래가 가장 많은
  // 평형을 미리 고른다.** 층은 가운데 층으로 채워 두는데 면적만 비워 두면, 단지를
  // 고르고 바로 실행했을 때 "입력값 확인 필요" 만 나온다. 목록은 거래량 순이라
  // 첫 번째가 그 단지에서 가장 흔한 평형이다.
  const keep = select.hidden ? Number(input.value) : Number(select.value);
  select.innerHTML = areas.map((a) => `<option value="${a}">${a} ㎡</option>`).join("");
  select.value = String(areas.includes(keep) ? keep : areas[0]);

  select.hidden = false;
  input.hidden = true;
  hint.textContent = `이 단지의 평형 ${areas.length}개`;
}

/**
 * 층은 자유 입력으로 두되, 그 단지의 실제 범위를 알려 주고 **가운데 층을 미리
 * 넣어 둔다.** 꼭 채워야 하는 칸인데 처음 쓰는 사람은 몇 층을 넣어야 할지 알 수
 * 없다. 가운데 층이면 그 단지에서 가장 평범한 값이라 적어도 틀린 자리는 아니다.
 */
function applyFloorRange(complex) {
  const hint = $("floor-hint");
  const input = $("floor");
  const min = complex?.floor_min;
  const max = complex?.floor_max;
  if (min === null || min === undefined || max === null || max === undefined) {
    input.min = FLOOR_LIMIT.min;
    input.max = FLOOR_LIMIT.max;
    hint.textContent = FLOOR_HINT;
    return;
  }
  // 입력칸의 min/max 를 그 단지로 좁힌다. collectFeatures 가 이 값을 그대로 본다.
  input.min = min;
  input.max = max;
  hint.textContent = `${min} ~ ${max}층`;

  // 비어 있거나 이 단지에 없는 층이면 가운데로 되돌린다. 사용자가 범위 안의 층을
  // 직접 넣어 둔 경우는 건드리지 않는다.
  const now = Number(input.value);
  if (!input.value || !Number.isFinite(now) || now < min || now > max) {
    input.value = String(Math.round((min + max) / 2));
  }
}

async function loadLocations(district) {
  const dongSelect = $("dong");
  const hint = $("complex-hint");
  locations = null;

  // 자치구가 바뀌면 이전 자치구의 단지·친 글자는 모두 무효다.
  // 준공연도도 여기 포함된다 — 단지에서 자동으로 채운 값이라 단지가 사라지면
  // 같이 사라져야 하는데, 전에는 이전 단지 값(1979)이 그대로 남아 있었다.
  selectedComplex = null;
  applyAreas(null);
  applyFloorRange(null);
  $("built_year").value = "";

  if (!district) {
    setPlaceholder(dongSelect, "자치구를 먼저 선택");
    // 자치구를 몰라도 이름으로 찾을 수 있다. "은마가 몇 구지" 를 먼저 풀어야만
    // 단지를 찾을 수 있으면, 아는 것(이름)을 두고 모르는 것부터 물어보는 셈이다.
    setComboPlaceholder("단지 이름으로 서울 전체에서 찾기", { enabled: true });
    return;
  }

  setPlaceholder(dongSelect, "불러오는 중…");
  setComboPlaceholder("불러오는 중…");

  try {
    locations = await getLocations(district);
  } catch (error) {
    const reason =
      error instanceof ApiError && error.code === "MODEL_NOT_READY"
        ? "단지 목록이 서버에 아직 배포되지 않았습니다."
        : error instanceof ApiError
          ? error.message
          : "단지 목록을 불러올 수 없습니다.";
    setPlaceholder(dongSelect, "목록 없음");
    setComboPlaceholder("목록 없음");
    hint.textContent = reason;
    districtMap?.syncDongs();
    return;
  }

  complexHintBase = "";
  hint.textContent = complexHintBase;

  dongSelect.innerHTML =
    `<option value="">전체</option>` +
    locations.dongs
      .map((d) => `<option value="${escapeHtml(d)}">${escapeHtml(d)}</option>`)
      .join("");
  dongSelect.disabled = false;
  setComboPlaceholder("단지 이름을 치거나 눌러서 고르기", { enabled: true });

  // 지도는 이 목록을 보고 고를 수 있는 동과 아닌 동을 나눈다.
  districtMap?.syncDongs();
}

// ---------------------------------------------------------------- 규제 표시

/**
 * 규제는 입력칸이 아니라 표시만 한다. 자치구와 계약일이 정해지면 고시 이력에서
 * 한 가지 답이 나오는 값이라, 사용자가 고를 여지가 없다. 예측 요청에서도 서버가
 * 같은 이력으로 채우므로 여기 보이는 것과 모델이 받는 값이 같다.
 */
/**
 * 계약일 시점의 기준금리를 보여준다. 입력칸은 없다 — 서버가 예측 요청에서 같은
 * 이력으로 채우므로, 여기 보이는 값과 모델이 받는 값이 같다.
 */
async function refreshBaseRate() {
  const line = $("base-rate-state");
  const on = $("contract_date").value;
  if (!on) {
    line.textContent = "";
    return;
  }

  let info;
  try {
    info = await getDefaults(on);
  } catch {
    line.textContent = "기준금리를 확인하지 못했습니다.";
    return;
  }

  line.textContent =
    info.base_rate === null || info.base_rate === undefined
      ? "기준금리 이력 없음"
      : `기준금리 ${info.base_rate.toFixed(2)}%`;

  showMarketNote(on);
}

/**
 * 시세 기준 달보다 뒤의 계약일은 전부 그 달의 시세 수준으로 계산된다.
 * 오늘 날짜가 기본값이라 거의 항상 해당되는데, 말 안 하면 모델이 이번 달 시세를
 * 아는 것처럼 보인다.
 */
function showMarketNote(on) {
  const note = $("market-note");
  if (!marketLastMonth || !on) {
    note.hidden = true;
    return;
  }
  const late = on.slice(0, 7) > marketLastMonth;
  note.hidden = !late;
  // 지수는 한 달 밀려 있다 (11월 지수 = 10월 실거래). 그 달까지는 전망이 아니다.
  if (late) note.textContent = `${marketLastMonth} 까지 실거래, 이후는 전망`;
}

async function refreshRegulation() {
  const line = $("regulation-state");
  const district = $("district").value;
  const on = $("contract_date").value;

  if (!district || !on) {
    line.textContent = "자치구를 고르면 규제가 표시됩니다.";
    return;
  }

  line.textContent = "확인 중…";
  let state;
  try {
    state = await getRegulation(district, on);
  } catch (error) {
    line.textContent =
      error instanceof ApiError && error.code === "MODEL_NOT_READY"
        ? "규제 이력을 서버에서 읽지 못했습니다. 예측은 규제 없음으로 계산됩니다."
        : "규제 상태를 확인하지 못했습니다.";
    return;
  }

  const on_ = [
    state.speculation_overheated && "투기과열지구",
    state.adjustment_target && "조정대상지역",
    state.land_permit && "토지거래허가구역",
  ].filter(Boolean);

  // 적용되는 규제만 적는다. 날짜·자치구는 바로 위 칸에 이미 있다.
  line.textContent = on_.length === 0 ? "규제 없음" : on_.join(" · ");
}

function setupLocations() {
  // 지도를 클릭해도 같은 select 의 change 가 일어나므로 여기 하나만 달면 된다.
  $("district").addEventListener("change", (event) => loadLocations(event.target.value));
  $("dong").addEventListener("change", (event) => fillComplexes(event.target.value));

  setupComplexCombo();
}

/** 쳐서 거르는 단지 목록. 마우스로도 키보드로도 같은 목록을 쓴다. */
function setupComplexCombo() {
  const { input, toggle, list } = comboEls();

  input.addEventListener("input", () => {
    comboQuery = input.value;
    if ($("district").value) fillComplexes($("dong").value);
    else fillGlobal(input.value);
  });

  // 칸을 누르면 목록이 열린다. 친 글자가 없으니 전체가 보인다.
  input.addEventListener("mousedown", () => {
    if (!comboOpen()) setTimeout(openCombo, 0);
  });

  toggle.addEventListener("mousedown", (event) => {
    event.preventDefault(); // 포커스를 input 에 둔 채로 연다
    if (comboOpen()) closeCombo();
    else {
      input.focus();
      openCombo();
    }
  });

  input.addEventListener("keydown", (event) => {
    if (event.key === "ArrowDown" || event.key === "ArrowUp") {
      event.preventDefault();
      if (!comboOpen()) openCombo();
      else setComboActive(comboActive + (event.key === "ArrowDown" ? 1 : -1));
      return;
    }
    if (event.key === "Enter" && comboOpen()) {
      event.preventDefault(); // 폼이 제출되지 않게
      if (comboItems[comboActive]) pickComboItem(comboItems[comboActive]);
      return;
    }
    if (event.key === "Escape" && comboOpen()) {
      event.preventDefault();
      closeCombo();
    }
  });

  // mousedown 으로 받는다. click 까지 가면 그 전에 blur 가 먼저 목록을 닫는다.
  list.addEventListener("mousedown", (event) => {
    const row = event.target.closest("[data-index]");
    if (!row) return;
    event.preventDefault();
    pickComboItem(comboItems[Number(row.dataset.index)]);
  });

  input.addEventListener("blur", () => {
    // blur 직후 바로 닫으면 목록 클릭이 먹지 않는 브라우저가 있어 한 틱 미룬다.
    setTimeout(() => {
      if (document.activeElement !== input) closeCombo();
    }, 0);
  });
}

function setupAutoValues() {
  $("district").addEventListener("change", refreshRegulation);
  $("contract_date").addEventListener("change", () => {
    refreshRegulation();
    refreshBaseRate();
  });
}

/**
 * 서버가 아는 값으로 입력칸을 미리 채운다. 사용자가 알아낼 이유가 없는 값들이다.
 * 실패해도 화면은 그대로 쓸 수 있어야 하므로 조용히 넘어간다.
 */
async function applyDefaults() {
  let info;
  try {
    info = await getDefaults();
  } catch {
    return; // 서버가 꺼져 있어도 폼은 쓸 수 있어야 한다
  }

  marketLastMonth = info.market_index_last_month ?? null;

  // 비어 있을 때만 채운다. 사용자가 이미 입력했으면 건드리지 않는다.
  const date = $("contract_date");
  if (!date.value) date.value = info.contract_date;

  refreshRegulation();
  refreshBaseRate();
}

function setupTabs() {
  const tabs = [...document.querySelectorAll('[role="tab"]')];
  tabs.forEach((tab) => {
    tab.addEventListener("click", () => {
      tabs.forEach((other) => {
        const selected = other === tab;
        other.setAttribute("aria-selected", String(selected));
        $(`panel-${other.dataset.tab}`).hidden = !selected;
      });
    });
  });
}

function setupPriceHint() {
  const hint = $("price-krw-hint");
  const error = document.querySelector('[data-error-for="price_krw"]');
  const hidden = $("price_krw");
  const update = () => {
    if (error) error.textContent = "";
    const krw = readPriceKrw();
    if (krw === OVER_MANWON) {
      hidden.value = "";
      hint.textContent = `만원 칸은 ${MAX_MANWON.toLocaleString("ko-KR")} 까지입니다. 1억 이상은 앞 칸에 넣으세요.`;
      hint.classList.add("warn");
      return;
    }
    if (krw === undefined || Number.isNaN(krw)) {
      hidden.value = "";
      hint.textContent = krw === undefined ? "예: 9억 2,500만원" : "숫자로 입력하세요.";
      hint.classList.toggle("warn", Number.isNaN(krw));
      return;
    }
    hidden.value = String(krw);
    const bad = priceRangeError(krw);
    hint.textContent = bad || `= ${formatKrw(krw)}`;
    hint.classList.toggle("warn", Boolean(bad));
  };
  [$("price_eok"), $("price_manwon")].forEach((input) => {
    input.addEventListener("input", update);
    input.addEventListener("change", update);
  });
  update();
}

/**
 * 개발용 가짜 응답. 배포한 화면처럼 보여야 하므로 켜는 버튼을 두지 않는다.
 * 쓸 일이 있으면 주소 끝에 ?mock=1 을 붙인다. 켜지면 배너가 뜬다.
 */
function setupMock() {
  useMock = new URLSearchParams(location.search).get("mock") === "1";
  $("mock-banner").hidden = !useMock;
}

/**
 * 칸을 고치면 그 칸의 오류 문구를 지운다.
 *
 * 전에는 다음 실행 때까지 남아 있어서, 값을 고쳐 놓고도 아래에는 옛날 오류가 그대로
 * 붙어 있었다 (25억을 넣었는데 "1,000만원 이상으로 입력하세요" 가 남는 식).
 */
function setupClearErrorOnEdit() {
  document.querySelectorAll(".field-error[data-error-for]").forEach((error) => {
    const input = $(error.dataset.errorFor);
    if (!input) return;
    const clear = () => {
      error.textContent = "";
    };
    input.addEventListener("input", clear);
    input.addEventListener("change", clear);
  });
}

/**
 * 첫 번째 오류 칸으로 화면을 옮긴다.
 *
 * '입력값 확인 필요' 박스는 탭 아래라 보이는데, 정작 비어 있는 칸은 위에 있어서
 * 안 보였다. 자치구를 안 고르고 실행하면 그 오류가 화면 위로 60px 벗어나 있었다.
 */
function scrollToFirstError(errors) {
  for (const field of Object.keys(errors)) {
    const error = document.querySelector(`[data-error-for="${field}"]`);
    if (!error || !error.textContent.trim()) continue;
    (error.closest(".field") ?? error).scrollIntoView({ behavior: "smooth", block: "center" });
    const input = $(field);
    if (input && !input.hidden && input.type !== "hidden") input.focus({ preventScroll: true });
    return;
  }
}

/**
 * 숫자 칸에서 Enter 를 치면 지금 보고 있는 탭을 실행한다.
 *
 * 폼에 submit 이 없어서 Enter 가 아무 일도 하지 않았다. 단지 콤보가 열려 있을 때는
 * 콤보가 먼저 Enter 를 먹고 preventDefault 하므로 (목록에서 고르는 동작), 여기서는
 * 넘긴다.
 */
function setupEnterToRun() {
  const form = $("feature-form");
  if (!form) return;
  form.addEventListener("keydown", (event) => {
    if (event.key !== "Enter" || event.defaultPrevented) return;
    const target = event.target;
    if (target.tagName === "TEXTAREA" || target.tagName === "BUTTON") return;
    if (target.closest?.(".result")) return;
    event.preventDefault();
    document.querySelector(".panel:not([hidden]) .run")?.click();
  });
}

/**
 * 진짜 실행 버튼이 화면 밖에 있을 때만 아래쪽 바를 띄운다.
 *
 * 1500x900 에서 버튼은 y=1053 이라 처음부터 화면 밖이고, 24개월 표를 펼친 뒤에는
 * 다시 실행하려고 1,000px 가까이 거슬러 올라가야 했다. 항상 떠 있는 바는 세로
 * 공간을 늘 먹으므로, 필요할 때만 보이게 한다.
 */
function setupRunBar() {
  const bar = $("action-bar");
  const proxy = $("run-bar-btn");
  if (!bar || !proxy) return;

  let watched = null;

  const sync = () => {
    const real = document.querySelector(".panel:not([hidden]) .run");
    watched = real;
    // 최근 실거래 탭에는 실행 버튼이 없다. 그대로 두면 이전 탭의 글자가 남아
    // 누르면 엉뚱한 기능이 돈다.
    proxy.hidden = !real;
    if (!watched) return;
    proxy.textContent = watched.textContent;
  };

  proxy.addEventListener("click", () => watched?.click());
  // 탭을 바꾸면 보는 버튼도 바뀐다. 패널의 hidden 이 바뀐 뒤에 다시 잡는다.
  document
    .querySelectorAll("[data-tab]")
    .forEach((tab) => tab.addEventListener("click", () => setTimeout(sync, 0)));
  sync();
}

// ---------------------------------------------------- 최근 실거래 둘러보기

const RECENT_LIMIT = 50;
let recentItems = [];
let recentOffset = 0;

/** 한 건을 한 줄로. 왼쪽은 어디·언제, 오른쪽은 얼마와 기준가 대비 격차. */
function recentRow(item, index) {
  const where = [item.dong, item.apartment_name].filter(Boolean).join(" ") || item.district;
  const spec = [
    item.area_m2 == null ? null : `${item.area_m2}㎡`,
    item.floor == null ? null : `${Math.round(item.floor)}층`,
  ]
    .filter(Boolean)
    .join(" · ");
  const flag = item.is_suspicious ? '<span class="recent-flag">의심</span>' : "";
  const why = [
    item.is_direct_deal ? "직거래" : null,
    `${item.gap >= 0 ? "+" : ""}${(item.gap * 100).toFixed(1)}%`,
  ]
    .filter(Boolean)
    .join(" · ");
  return `
    <li>
      <button type="button" class="recent-row${item.is_suspicious ? " is-flagged" : ""}" data-recent="${index}">
        <span class="recent-where">${escapeHtml(where)}${flag}</span>
        <span class="recent-price">${escapeHtml(formatKrw(item.price_krw))}</span>
        <span class="recent-when">${escapeHtml(item.contract_date.slice(5))} · ${escapeHtml(spec)}</span>
        <span class="recent-ref">기준 ${escapeHtml(formatKrw(item.reference_price_krw))} · ${why}</span>
      </button>
    </li>`;
}

function renderRecent(container, data) {
  recentItems = data.items;
  if (data.items.length === 0) {
    container.innerHTML = `<p class="hint">조건에 맞는 거래가 없습니다.</p>`;
    return;
  }
  const page = Math.floor(recentOffset / RECENT_LIMIT) + 1;
  const pages = Math.max(1, Math.ceil(data.total / RECENT_LIMIT));
  const first = recentOffset + 1;
  const last = recentOffset + data.items.length;
  const nav =
    pages === 1
      ? `<p class="recent-more">${data.total.toLocaleString()}건 전부</p>`
      : `<div class="recent-pager">
           <button type="button" data-page="prev"${recentOffset === 0 ? " disabled" : ""}>← 이전</button>
           <span>${first.toLocaleString()}–${last.toLocaleString()} / ${data.total.toLocaleString()}건 · ${page} / ${pages} 쪽</span>
           <button type="button" data-page="next"${page >= pages ? " disabled" : ""}>다음 →</button>
         </div>`;
  container.innerHTML =
    `<ul class="recent-list">${data.items.map(recentRow).join("")}</ul>` + nav;
}

async function loadRecent() {
  const container = $("result-recent");
  const count = $("recent-count");
  const note = $("recent-note");
  if (!container) return;

  const district = $("recent-district").value || null;
  const suspicious = $("recent-filter").value;
  container.innerHTML = `<p class="hint">불러오는 중…</p>`;

  try {
    const data = await getRecentTransactions({
      district,
      suspicious,
      limit: RECENT_LIMIT,
      offset: recentOffset,
    });
    // 거르기를 바꾸면 건수가 줄어 지금 쪽이 범위 밖일 수 있다. 그러면 첫 쪽으로.
    if (data.items.length === 0 && recentOffset > 0) {
      recentOffset = 0;
      return loadRecent();
    }
    renderRecent(container, data);
    const scope = district ?? "서울 전체";
    count.textContent = `${scope} ${data.total.toLocaleString()}건 · 전체 ${data.rows.toLocaleString()}건 중 의심 ${data.suspicious.toLocaleString()}건`;
    note.textContent = data.data_note ?? "";
    note.hidden = !data.data_note;
  } catch (error) {
    count.textContent = "";
    note.hidden = true;
    renderError(container, error);
  }
}

/**
 * 거래 한 건을 눌렀을 때. 그 조건을 왼쪽 입력에 채우고 시세 전망으로 넘어간다.
 *
 * 목록에서 수상한 건을 발견하면 다음에 궁금한 것은 "이 단지가 앞으로 어떻게 되나"
 * 이지, 같은 값을 손으로 다시 넣는 일이 아니다.
 */
/**
 * 실제 거래의 전용면적을 입력에 넣는다. 목록에 없으면 **넣어서** 고른다.
 *
 * 단지의 평형 목록은 거래가 많은 것만 추린 것이라 (`top_areas`), 실제 거래의 면적이
 * 빠져 있는 일이 흔하다 — 최근 3개월 거래의 86%가 그렇다. 전에는 목록에 없으면
 * 숨겨진 숫자칸에만 넣었는데, 화면에는 여전히 조회표가 고른 다른 평형이 떠 있어서
 * **거래와 다른 면적으로 예측이 나갔다.** 17.69㎡ 거래를 눌렀는데 20.6㎡ 가 들어간
 * 식이다. 그 거래가 그 면적으로 있었다는 것이 증거이므로 목록에 더한다.
 */
function setAreaFromDeal(area) {
  const select = $("area_select");
  const input = $("area_m2");
  if (select.hidden) {
    input.value = String(area);
    return;
  }
  if (![...select.options].some((o) => Number(o.value) === area)) {
    const option = new Option(`${area} ㎡`, String(area));
    const after = [...select.options].find((o) => Number(o.value) > area);
    select.add(option, after ?? null);
    const hint = $("area-hint");
    if (hint) hint.textContent = `이 단지의 평형 ${select.options.length}개 (실거래 추가)`;
  }
  select.value = String(area);
}

async function openInForecast(item) {
  const district = $("district");
  if (district.value !== item.district) {
    district.value = item.district;
    await loadLocations(item.district);
  }
  if (item.dong) $("dong").value = item.dong;

  const complex = locations?.complexes.find((c) => c.complex_id === item.complex_id);
  if (complex) chooseComplex(complex);

  if (item.area_m2 != null) setAreaFromDeal(item.area_m2);
  if (item.floor != null) {
    // 단지의 층 범위는 학습 데이터에서 나온 것이라 실제보다 좁을 수 있다. 이 거래가
    // 그 층에서 실제로 일어났다는 것이 증거이므로, 범위를 그만큼 넓힌다. 클램프하면
    // 화면의 층과 실제 거래의 층이 달라진다.
    const input = $("floor");
    const floor = Math.round(item.floor);
    if (input.min !== "" && floor < Number(input.min)) input.min = String(floor);
    if (input.max !== "" && floor > Number(input.max)) input.max = String(floor);
    input.value = String(floor);
    const hint = $("floor-hint");
    if (hint) hint.textContent = `${input.min} ~ ${input.max}층`;
  }

  $("tab-forecast").click();
  $("panel-forecast").querySelector(".run")?.click();
}

function setupRecent() {
  const container = $("result-recent");
  const tab = $("tab-recent");
  if (!container || !tab) return;

  // 조건이 바뀌면 첫 쪽부터 본다. 3쪽을 보다 자치구를 바꿨는데 3쪽이 나오면
  // 왜 그 거래들이 나오는지 알 수 없다.
  const reload = () => {
    recentOffset = 0;
    return loadRecent();
  };

  const own = $("recent-district");
  own.innerHTML =
    `<option value="">서울 전체</option>` +
    SEOUL_DISTRICTS.map((d) => `<option value="${d}">${d}</option>`).join("");

  // 탭을 열 때 불러온다. 버튼을 하나 더 두면 누를 것이 늘기만 한다.
  tab.addEventListener("click", () => {
    own.value = $("district").value; // 왼쪽에서 고른 자치구를 이어받는다
    reload();
  });
  $("recent-filter").addEventListener("change", reload);
  own.addEventListener("change", reload);
  // 왼쪽 자치구를 바꾸면 이 탭도 따라간다. 반대 방향으로는 안 옮긴다 — 목록에서
  // 다른 자치구를 둘러본다고 가격 예측용으로 골라 둔 단지가 날아가면 안 된다.
  // 목록의 한 건을 누르면 그때 왼쪽이 그 단지로 옮겨 간다.
  $("district").addEventListener("change", () => {
    own.value = $("district").value;
    if (!$("panel-recent").hidden) reload();
  });

  container.addEventListener("click", async (event) => {
    const pager = event.target.closest("[data-page]");
    if (pager) {
      recentOffset = Math.max(
        0,
        recentOffset + (pager.dataset.page === "next" ? RECENT_LIMIT : -RECENT_LIMIT),
      );
      await loadRecent();
      // 쪽을 넘기면 목록 맨 위부터 읽는다. 안쪽에서 구르는 목록이라 스크롤이
      // 그대로 남으면 새 쪽의 가운데가 보인다.
      container.querySelector(".recent-list")?.scrollTo({ top: 0 });
      return;
    }
    const row = event.target.closest("[data-recent]");
    if (!row) return;
    const item = recentItems[Number(row.dataset.recent)];
    if (item) openInForecast(item);
  });
}

const RESULT_IDS = ["result-price", "result-anomaly", "result-forecast", "result-recent"];

/**
 * 입력이 바뀌면 이미 떠 있는 결과를 지운다.
 *
 * 전에는 결과가 그대로 남아서, 자치구를 강남구에서 노원구로 바꿔도 화면 아래에는
 * 강남 은마 36억이 그대로 있었다. 바뀐 입력에 맞지 않는 숫자가 남아 있으면 그게
 * 새 자치구의 값인 줄 알게 된다.
 */
function clearResults() {
  for (const id of RESULT_IDS) {
    const el = $(id);
    if (el) el.innerHTML = "";
  }
}

function setupClearResultsOnEdit() {
  const form = $("feature-form");
  if (!form) return;
  // 결과 칸도 폼 안에 있다. 거기서 난 이벤트(금리 버튼, 숫자로 보기)까지 올라오므로
  // 결과 안에서 시작한 것은 넘긴다 — 안 그러면 결과가 자기 자신을 지운다.
  const onEdit = (event) => {
    if (event.target.closest?.(".result")) return;
    clearResults();
  };
  form.addEventListener("input", onEdit);
  form.addEventListener("change", onEdit);
}

/** 계약일 상한. 그보다 먼 미래는 서버가 막는다 (MAX_CONTRACT_DATE_YEARS_AHEAD). */
function setupContractDateRange() {
  const input = $("contract_date");
  if (!input) return;
  const limit = new Date();
  limit.setFullYear(limit.getFullYear() + 1);
  input.max = limit.toISOString().slice(0, 10);
}

function setupRunButtons() {
  document.querySelectorAll("[data-run]").forEach((button) => {
    button.addEventListener("click", () => handleRun(button.dataset.run, button));
  });
}

setupDistricts();
setupLocations();
setupAutoValues();
districtMap = setupDistrictMap($("district-map"), $("district"), $("dong"));
setupTabs();
setupPriceHint();
setupClearErrorOnEdit();
setupEnterToRun();
setupRecent();
setupRunBar();
setupClearResultsOnEdit();
setupContractDateRange();
setupMock();
setupRunButtons();
applyDefaults();
