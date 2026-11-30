"""화면 지도(자치구 + 법정동) 생성기.

`ui/seoul-geo.js` 와 `ui/seoul-dong-geo.js` 를 만든다. 둘 다 **자동 생성 파일**이라
직접 고치지 말고 이 스크립트를 다시 돌린다.

왜 한 스크립트에서 둘 다 만드나
--------------------------------
자치구 경계와 법정동 경계를 서로 다른 출처에서 가져오면 경계가 미세하게 어긋난다.
지도를 확대하면서 자치구 윤곽을 동 윤곽으로 바꿔 그리는 순간 그 차이가 튄다.
그래서 **법정동 경계 하나만 받아서**, 자치구는 그 안에서 동들을 합쳐(dissolve) 만든다.
두 레이어가 같은 선을 공유하므로 확대해도 어긋나지 않는다.

출처
----
법정동 경계 GeoJSON (EPSG:4326). 원자료는 국가공간정보포털의
`LSMD_ADM_SECT_UMD_11`(행정구역 읍면동/법정동, 서울) 공공데이터이고,
EPSG:5186 → EPSG:4326 변환과 단순화를 거친 사본을 받아 쓴다.

투영
----
등거리 원통도법(equirectangular). 서울 정도의 좁은 범위에서는 위도에
cos 보정만 넣으면 모양 왜곡이 눈에 띄지 않고, 브라우저에서 추가 계산이 필요 없다.

사용법
------
    pip install -e ".[map]"                         # shapely 가 필요하다
    python scripts/build_map_geo.py                 # 원본을 내려받아 생성
    python scripts/build_map_geo.py --source a.json # 받아 둔 파일로 생성

생성 결과(`ui/seoul-geo.js`, `ui/seoul-dong-geo.js`)는 저장소에 들어 있다.
경계가 바뀌거나 단순화 강도를 조정할 때만 다시 돌리면 된다.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from shapely.algorithms.polylabel import polylabel
from shapely.geometry import MultiPolygon, Polygon, shape
from shapely.ops import unary_union

ROOT = Path(__file__).resolve().parents[1]
UI = ROOT / "ui"

SOURCE_URL = "https://raw.githubusercontent.com/ijin5/assignment2-seoul-rent/main/public/seoul_legaldong.geojson"

# 자치구 전체 지도의 크기. 폭을 고정하고 높이는 서울의 실제 가로세로비로 정한다.
MAP_WIDTH = 760

# 단순화 강도(투영 후 좌표 단위 = 화면 px). 자치구는 전체를 한 화면에 담으므로
# 거칠어도 되고, 법정동은 확대해서 보므로 더 촘촘해야 한다. 값을 올리면 파일이
# 작아지는 대신 해안선·하천 경계가 각지게 보인다.
TOLERANCE_DISTRICT = 0.7
TOLERANCE_DONG = 0.35

# 너무 작은 조각은 버린다 (한강의 작은 섬, 측량상 생긴 부스러기).
MIN_AREA_DISTRICT = 1.5
MIN_AREA_DONG = 0.25

# 이 폭보다 얇은 조각은 없앤다 (단위 = 화면 px). despike() 참고.
SLIVER_WIDTH = 0.08

# 좌표 소수점 자리. 1자리면 0.1px 라서 화면에서 구분되지 않는다.
POLYLABEL_TOLERANCE = 1.0
PRECISION = 1


@dataclass(frozen=True)
class Projection:
    """경위도를 화면 좌표로 옮긴다. 두 레이어가 반드시 같은 값을 써야 한다."""

    lon0: float
    lat1: float
    scale: float
    kx: float

    def __call__(self, lon: float, lat: float) -> tuple[float, float]:
        return ((lon - self.lon0) * self.kx * self.scale, (self.lat1 - lat) * self.scale)


def build_projection(bounds: tuple[float, float, float, float]) -> tuple[Projection, int]:
    min_lon, min_lat, max_lon, max_lat = bounds
    kx = math.cos(math.radians((min_lat + max_lat) / 2))
    scale = MAP_WIDTH / ((max_lon - min_lon) * kx)
    height = math.ceil((max_lat - min_lat) * scale)
    return Projection(lon0=min_lon, lat1=max_lat, scale=scale, kx=kx), height


def to_screen(geom, project: Projection):
    """경위도 도형을 화면 좌표 도형으로 바꾼다."""

    def ring(coords):
        return [project(x, y) for x, y, *_ in coords]

    polys = geom.geoms if isinstance(geom, MultiPolygon) else [geom]
    return MultiPolygon(
        [Polygon(ring(p.exterior.coords), [ring(h.coords) for h in p.interiors]) for p in polys]
    )


def despike(geom):
    """폭 0 에 가까운 조각을 없앤다.

    동들을 합치면 맞닿은 경계의 좌표가 완전히 같지 않아서 바늘 같은 틈이 남는다.
    면적이 0 이라 면적 기준으로는 안 걸러지는데, 선으로 그리면 테두리 밖으로
    털처럼 삐져나온다. 조금 부풀렸다가 같은 만큼 줄이면 그 폭보다 얇은 것만 사라진다.
    """
    cleaned = geom.buffer(SLIVER_WIDTH).buffer(-SLIVER_WIDTH)
    return cleaned if not cleaned.is_empty else geom


def to_path(geom, tolerance: float, min_area: float) -> str:
    """SVG path 문자열. 구멍(내부 링)도 그대로 살린다 — 안 그리면 섬이 메워진다."""
    simple = despike(geom).simplify(tolerance, preserve_topology=True)
    polys = simple.geoms if isinstance(simple, MultiPolygon) else [simple]

    out: list[str] = []
    for poly in polys:
        if poly.is_empty or poly.area < min_area:
            continue
        # 링마다 따로 재야 한다. 바깥은 충분히 큰데 안쪽 구멍만 부스러기인 경우가 있다.
        for ring in [poly.exterior, *poly.interiors]:
            pts = list(ring.coords)[:-1]  # 마지막 점은 첫 점과 같다. Z 가 닫아 준다.
            if len(pts) < 3 or Polygon(ring).area < min_area:
                continue
            head = f"M{pts[0][0]:.{PRECISION}f} {pts[0][1]:.{PRECISION}f}"
            rest = "".join(f"L{x:.{PRECISION}f} {y:.{PRECISION}f}" for x, y in pts[1:])
            out.append(f"{head}{rest}Z")
    return "".join(out)


def label_point(geom) -> tuple[float, float]:
    """라벨 자리. 가장 큰 조각에서 **경계로부터 가장 먼 점**을 쓴다.

    중심점은 U자 모양에서 도형 밖으로 나간다. representative_point() 는 안쪽인 건
    보장하지만 '가운데를 가로지르는 선 위의 한 점' 이라 좁은 목에 걸리기 쉽고, 그러면
    글자가 경계를 넘어간다 ("서대문" 이 종로 쪽으로 삐져나가던 이유). polylabel 은
    도형 안에서 경계와 가장 멀리 떨어진 점을 찾는다 — 글자를 놓을 자리가 가장 넓은
    곳이다.
    """
    polys = list(geom.geoms) if isinstance(geom, MultiPolygon) else [geom]
    biggest = max(polys, key=lambda p: p.area)
    try:
        point = polylabel(biggest, tolerance=POLYLABEL_TOLERANCE)
    except Exception:  # noqa: BLE001 - 아주 가늘거나 깨진 도형
        point = biggest.representative_point()
    return round(point.x, PRECISION), round(point.y, PRECISION)


def load_source(source: str | None) -> dict:
    if source:
        return json.loads(Path(source).read_text(encoding="utf-8"))
    print(f"내려받는 중: {SOURCE_URL}", file=sys.stderr)
    with urllib.request.urlopen(SOURCE_URL, timeout=120) as response:  # noqa: S310
        return json.loads(response.read().decode("utf-8"))


HEADER = """// {title}
// 자동 생성 파일. 직접 고치지 말고 `python scripts/build_map_geo.py` 를 다시 돌린다.
//
// 출처: 국가공간정보포털 LSMD_ADM_SECT_UMD_11 (행정구역 읍면동/법정동, 서울)
// 투영: 등거리 원통도법. 자치구와 법정동이 같은 좌표계를 쓰므로 확대해도 어긋나지 않는다.
// lx, ly 는 라벨을 놓을 지점이다.
"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", help="받아 둔 법정동 GeoJSON 경로 (없으면 내려받는다)")
    args = parser.parse_args()

    data = load_source(args.source)
    features = data["features"]
    print(f"법정동 폴리곤 {len(features)}개", file=sys.stderr)

    # 1) 동별 도형을 모으고 구별로 묶는다.
    by_district: dict[str, list[tuple[str, object]]] = {}
    for feature in features:
        props = feature["properties"]
        by_district.setdefault(props["SIGUNGU_NM"], []).append(
            (props["LEGAL_DONG_NM"], shape(feature["geometry"]).buffer(0))
        )

    # 2) 구 도형은 그 구의 동들을 합쳐서 만든다. 같은 선을 공유하게 하려는 것.
    districts = {name: unary_union([g for _, g in items]) for name, items in by_district.items()}

    # 3) 투영은 서울 전체 범위에 맞춰 한 번만 정하고 두 레이어가 공유한다.
    whole = unary_union(list(districts.values()))
    project, height = build_projection(whole.bounds)
    print(f"지도 크기 {MAP_WIDTH} x {height}", file=sys.stderr)

    gu_rows = []
    for name in sorted(districts):
        screen = to_screen(districts[name], project)
        lx, ly = label_point(screen)
        path = to_path(screen, TOLERANCE_DISTRICT, MIN_AREA_DISTRICT)
        gu_rows.append(f'  {{ name: "{name}", lx: {lx}, ly: {ly}, d: "{path}" }},')

    (UI / "seoul-geo.js").write_text(
        HEADER.format(title="서울 25개 자치구 경계.")
        + f"\nexport const MAP_WIDTH = {MAP_WIDTH};\n"
        + f"export const MAP_HEIGHT = {height};\n\n"
        + "export const SEOUL_GEO = [\n"
        + "\n".join(gu_rows)
        + "\n];\n",
        encoding="utf-8",
    )

    dong_blocks = []
    total_dongs = 0
    for name in sorted(by_district):
        rows = []
        for dong, geom in sorted(by_district[name]):
            screen = to_screen(geom, project)
            path = to_path(screen, TOLERANCE_DONG, MIN_AREA_DONG)
            if not path:
                continue  # 전부 걸러질 만큼 작은 동 (화면에서 보이지도 않는다)
            lx, ly = label_point(screen)
            rows.append(f'    {{ name: "{dong}", lx: {lx}, ly: {ly}, d: "{path}" }},')
            total_dongs += 1
        dong_blocks.append(f'  "{name}": [\n' + "\n".join(rows) + "\n  ],")

    (UI / "seoul-dong-geo.js").write_text(
        HEADER.format(title="서울 법정동 경계. 자치구를 확대했을 때 그린다.")
        + "//\n// 자치구 이름으로 묶여 있다. 화면은 지금 확대한 구의 배열만 그리면 된다.\n"
        + "\nexport const SEOUL_DONG_GEO = {\n"
        + "\n".join(dong_blocks)
        + "\n};\n",
        encoding="utf-8",
    )

    print(f"자치구 {len(gu_rows)}개, 법정동 {total_dongs}개 생성", file=sys.stderr)
    for path in (UI / "seoul-geo.js", UI / "seoul-dong-geo.js"):
        print(f"  {path.relative_to(ROOT)}  {path.stat().st_size / 1024:.0f}KB", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
