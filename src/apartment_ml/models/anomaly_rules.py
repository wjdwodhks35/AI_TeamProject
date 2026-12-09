"""이상거래 규칙 판정.

왜 규칙을 같이 두는가
---------------------
분류 모델의 레이블은 "같은 조건 기준가에서 20~30% 벗어난 거래" 인데 (싼 쪽·비싼 쪽
모두), 분류 입력 13개 컬럼에는 **기준가가 들어 있지 않다.** 기준가를 주면 모델이
레이블 공식을 그대로 되계산하므로 일부러 뺀 것이다. 그 결과 모델은 규칙을 복원하지
못하고 상관있는 흔적만 줍는다.

그런데 API 응답에는 회귀가 낸 기준가(`reference_price_krw`)가 **이미 들어 있다.**
그 재료로 만든 한 줄 규칙이 모델보다 낫다 (test 28,980건, 실제 이상 1,897건):

    판정                                    정밀도   재현율     F1
    분류 모델 (decision_tree)                 0.091   0.151   0.113
    직거래                                   0.353   0.131   0.191
    기준가 대비 ±20% 밖                       0.414   0.178   0.249
    둘 중 하나 (= SUSPECT)                    0.357   0.254   0.297
    둘 다 (= STRONG)                         0.615   0.055   0.101

둘 다 해당하면 5건 중 3건이 실제 이상이다. 그래서 3단계로 나눠 돌려준다.

싼 쪽과 비싼 쪽이 왜 이렇게 다른가
---------------------------------
규칙이 잡아내는 비율이 방향에 따라 크게 다르다:

    싼  쪽 이상   709건 중 기준가 -20% 이하로 걸린 것  259건 (36.5%)
    비싼 쪽 이상 1,188건 중 기준가 +20% 이상으로 걸린 것   73건 ( 6.1%)

회귀가 로그가격 MSE로 학습돼서 **비싼 거래는 설명변수(전용면적·층·단지등급·연도)로
맞춰버린다.** 비싸게 팔릴 이유가 입력에 들어 있으니 잔차가 남지 않는다. 반대로
비정상적으로 싼 거래는 싼 이유가 입력에 없다 — 가족 간 증여성 거래, 급매, 특수 물건은
면적이나 층으로 설명되지 않으므로 잔차로 남는다. 그래서 회귀 잔차 기반 규칙은
구조적으로 싼 쪽에 강하다.

즉 `direction="both"` 로 레이블을 넓히면 재현율이 떨어지는 것은 규칙이 나빠진 게
아니라, 넓힌 쪽이 애초에 회귀 잔차로는 보이지 않는 영역이기 때문이다.

이 판정이 뜻하는 것은 **"같은 조건의 주변 거래에서 가격이 크게 벗어났다"** 이지
"불법이다" 가 아니다. 싸게도 비싸게도 팔린 데에 정상적인 이유가 있을 수 있다
(가족 간 거래, 급매, 특수 물건, 리모델링, 로열층).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

# 기준가에서 이만큼(절댓값) 벗어나면 규칙이 걸린다. 싼 쪽·비싼 쪽 모두 본다.
# SUSPECT(= 격차 또는 직거래) 기준 test F1 이 가장 높은 값으로 골랐다:
#   ±10% 0.229 / ±15% 0.281 / **±20% 0.297** / ±25% 0.290 / ±30% 0.250
GAP_THRESHOLD = 0.20


class RuleLevel(StrEnum):
    STRONG = "strong"
    SUSPECT = "suspect"
    NORMAL = "normal"


LEVEL_LABEL = {
    RuleLevel.STRONG: "강한 의심",
    RuleLevel.SUSPECT: "의심",
    RuleLevel.NORMAL: "의심 아님",
}


@dataclass(frozen=True)
class RuleVerdict:
    level: RuleLevel
    reasons: list[str] = field(default_factory=list)

    @property
    def label(self) -> str:
        return LEVEL_LABEL[self.level]


def rule_verdict(price_gap_pct: float | None, is_direct_deal: bool | None = None) -> RuleVerdict:
    """회귀 기준가 대비 격차와 직거래 여부로 판정한다.

    ``price_gap_pct`` 는 (실제가격 / 기준가 - 1) × 100 이다. 기준가를 모르면
    (가격 모델 미준비) 판정하지 않는다. 격차는 싼 쪽·비싼 쪽을 모두 본다.
    """
    if price_gap_pct is None:
        return RuleVerdict(RuleLevel.NORMAL, ["기준가격이 없어 규칙 판정을 하지 않았습니다."])

    gap = price_gap_pct / 100.0
    off = abs(gap) >= GAP_THRESHOLD
    direct = bool(is_direct_deal)

    reasons: list[str] = []
    if off:
        side = "쌉니다" if gap < 0 else "비쌉니다"
        reasons.append(
            f"기준가격보다 {abs(price_gap_pct):.0f}% {side} "
            f"(어느 쪽으로든 {GAP_THRESHOLD * 100:.0f}% 이상이면 걸립니다)."
        )
    if direct:
        reasons.append(
            "중개 없이 직접 거래했습니다. 이상거래로 확인된 건에 직거래가 몰려 있습니다."
        )

    if off and direct:
        reasons.append("두 조건이 겹칩니다. 이 경우 5건 중 3건이 실제 이상거래였습니다.")
        return RuleVerdict(RuleLevel.STRONG, reasons)
    if off or direct:
        return RuleVerdict(RuleLevel.SUSPECT, reasons)

    if is_direct_deal is None:
        reasons.append("직거래 여부를 보내면 판정이 정확해집니다.")
    return RuleVerdict(RuleLevel.NORMAL, reasons)
