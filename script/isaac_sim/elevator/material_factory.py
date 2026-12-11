"""USD material 빌딩 + 바인딩 유틸리티.

button_controller, indicator_controller 가 공유한다.
"""

import math

from pxr import Usd, UsdShade, UsdGeom, Sdf, Gf


def make_emissive_material(stage, material_path: str):
    """UsdPreviewSurface 기반 emissive material.
       diffuseColor + emissiveColor 모두 텍스처 rgb 에 연결 → 발광 + 비발광 시 검정.
       opacity 미사용 (완전 불투명) — PNG 투명 배경이 cutout 으로 처리되어
       mesh 가 see-through 되는 것을 막음.
    """
    material = UsdShade.Material.Define(stage, material_path)
    shader = UsdShade.Shader.Define(stage, f"{material_path}/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")

    texture_shader = UsdShade.Shader.Define(stage, f"{material_path}/Tex")
    texture_shader.CreateIdAttr("UsdUVTexture")
    texture_file_input = texture_shader.CreateInput("file", Sdf.ValueTypeNames.Asset)
    texture_shader.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("clamp")
    texture_shader.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("clamp")
    texture_shader.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)

    uv_reader = UsdShade.Shader.Define(stage, f"{material_path}/UV")
    uv_reader.CreateIdAttr("UsdPrimvarReader_float2")
    uv_reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    uv_reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)

    texture_shader.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
        uv_reader.ConnectableAPI(), "result"
    )
    # diffuse + emissive 모두 텍스처 rgb 에 연결 (검정 배경에 밝게 빛나는 LED 효과)
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
        texture_shader.ConnectableAPI(), "rgb"
    )
    shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
        texture_shader.ConnectableAPI(), "rgb"
    )
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.8)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return material, texture_file_input


def _uv_center_transform(rotation_deg: float, flip_u: bool):
    """UV 중심(0.5,0.5) 고정 회전+선택적 U-반전의 (scale, translation) 계산.
    UsdTransform2d: out = Rot(rotation)·(scale⊙in) + translation. 중심이 불변이도록 translation 산출."""
    rot = math.radians(rotation_deg)
    cos_r, sin_r = math.cos(rot), math.sin(rot)
    scale_u = -1.0 if flip_u else 1.0
    scaled_center = (0.5 * scale_u, 0.5)
    rotated_x = scaled_center[0] * cos_r - scaled_center[1] * sin_r
    rotated_y = scaled_center[0] * sin_r + scaled_center[1] * cos_r
    translation = (0.5 - rotated_x, 0.5 - rotated_y)
    return (scale_u, 1.0), translation


def make_button_led_material(stage, material_path: str, texture_path: str,
                             symbol_rotation_deg: float = 0.0, symbol_flip_u: bool = True,
                             emissive_color=(1.0, 1.0, 1.0), glow: float = 5.0,
                             bg_color=(0.0, 0.0, 0.0)):
    """버튼 LED material — 텍스처(검정 배경 + 밝은 심볼)를 색·세기·배경색으로 구성.

    rgb = 텍스처 × (emissive_color × glow) + bg_color → 심볼(텍스처 밝은 부분)은 emissive_color 로
    HDR 발광하고, 배경(텍스처 검정=0)은 bg_color 로 채워진다(불투명).
    표면색은 별도 BaseTex에서 고정하고, Tex는 발광만 제어한다. glow=0에서도
    심볼은 외부 조명으로 보이며 스스로 빛나지 않는다.
      emissive_color: 심볼 발광색 (도메인 랜덤화 대상)
      glow:           발광 세기(HDR 부스트)
      bg_color:       점등 시 배경색 (도메인 랜덤화 대상; 어두운 톤 권장 — 밝으면 배경도 발광)
    symbol_rotation_deg/symbol_flip_u: 캡 radial UV 에서 기호가 회전/반전돼 보이는 것을 UV 중심
    기준으로 보정(패널 −X 장착 + 캡 radial UV 보정값). 시각 확인 후 조정 가능."""
    material = UsdShade.Material.Define(stage, material_path)
    shader = UsdShade.Shader.Define(stage, f"{material_path}/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")

    texture_shader = UsdShade.Shader.Define(stage, f"{material_path}/Tex")
    texture_shader.CreateIdAttr("UsdUVTexture")
    texture_shader.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(texture_path))
    texture_shader.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("clamp")
    texture_shader.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("clamp")
    # rgb = 텍스처 × scale + bias.
    #   scale = 발광색 × 세기 → 심볼(텍스처 밝은 부분)이 그 색으로 HDR 발광
    #   bias  = 배경색        → 텍스처 검정(=0) 부분이 배경색으로 채워짐(0×scale+bias)
    texture_shader.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(
        Gf.Vec4f(emissive_color[0] * glow, emissive_color[1] * glow, emissive_color[2] * glow, 1.0))
    texture_shader.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(
        Gf.Vec4f(bg_color[0], bg_color[1], bg_color[2], 0.0))
    texture_shader.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    texture_shader.CreateOutput("a", Sdf.ValueTypeNames.Float)

    uv_reader = UsdShade.Shader.Define(stage, f"{material_path}/UV")
    uv_reader.CreateIdAttr("UsdPrimvarReader_float2")
    uv_reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    uv_reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)

    # 기호 방향 보정(UV 중심 회전/반전) — 캡 radial UV 에서 digit 이 돌아/뒤집혀 보이는 것 교정.
    uv_scale, uv_translation = _uv_center_transform(symbol_rotation_deg, symbol_flip_u)
    uv_xform = UsdShade.Shader.Define(stage, f"{material_path}/UVXform")
    uv_xform.CreateIdAttr("UsdTransform2d")
    uv_xform.CreateInput("in", Sdf.ValueTypeNames.Float2).ConnectToSource(
        uv_reader.ConnectableAPI(), "result")
    uv_xform.CreateInput("rotation", Sdf.ValueTypeNames.Float).Set(float(symbol_rotation_deg))
    uv_xform.CreateInput("scale", Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(*uv_scale))
    uv_xform.CreateInput("translation", Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(*uv_translation))
    uv_xform.CreateOutput("result", Sdf.ValueTypeNames.Float2)

    texture_shader.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
        uv_xform.ConnectableAPI(), "result"
    )
    # 불투명 유지: subset 을 body 캡에 직접 바인딩하므로 opacity cutout 이면 캡이 see-through 된다.
    # 반사 표면색과 발광을 분리한다. OFF의 밝기를 낮추기 위해 심볼을 지우거나
    # ON 때 diffuse까지 HDR로 증폭하지 않는다. Hall style 변경 시 file도 함께 갱신한다.
    base_texture = UsdShade.Shader.Define(stage, f"{material_path}/BaseTex")
    base_texture.CreateIdAttr("UsdUVTexture")
    base_texture.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(texture_path))
    base_texture.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("clamp")
    base_texture.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("clamp")
    base_texture.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(0.25, 0.25, 0.25, 1.0))
    base_texture.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
        uv_xform.ConnectableAPI(), "result"
    )
    base_texture.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
        base_texture.ConnectableAPI(), "rgb"
    )
    shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
        texture_shader.ConnectableAPI(), "rgb"
    )
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.8)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return material


def set_button_led_appearance(stage, material: UsdShade.Material,
                              emissive_color=(1.0, 1.0, 1.0), glow: float = 5.0,
                              bg_color=(0.0, 0.0, 0.0)):
    """[A] 이미 만들어 바인딩한 LED 머티리얼의 발광 세기/배경만 갱신 — 셰이더 입력(scale/bias)만 저작.
    make_button_led_material 과 동일 수식(rgb = 텍스처 × scale + bias)이라 결과는 같지만, 머티리얼
    재생성/재바인딩이 없다. **시뮬 중 호출해도 Looks 셰이더 prim 만 바뀌어 강체(버튼 body) 물리
    리셋이 일어나지 않는다** — led_on/off 가 버튼 body 를 튕겨내 pusher 를 삼키던 문제의 해법.
      scale = 발광색 × glow,  bias = 배경색."""
    tex = UsdShade.Shader.Get(stage, material.GetPrim().GetPath().AppendChild("Tex"))
    if not tex:
        return
    tex.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(
        Gf.Vec4f(emissive_color[0] * glow, emissive_color[1] * glow, emissive_color[2] * glow, 1.0))
    tex.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(
        Gf.Vec4f(bg_color[0], bg_color[1], bg_color[2], 0.0))


def bind_material(stage, prim_path: str, material: UsdShade.Material):
    """주어진 prim 및 그 안의 모든 Gprim(Mesh/Cube/Sphere/...) 에 material 바인딩.
    referenced asset 의 Xform wrapper 만 매칭됐을 때도 내부 mesh 까지 영향."""
    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        return
    # 1) prim 자체에 (Mesh 면 직접, Xform 이면 자손 fallback 용)
    UsdShade.MaterialBindingAPI.Apply(prim)
    UsdShade.MaterialBindingAPI(prim).Bind(
        material, bindingStrength=UsdShade.Tokens.strongerThanDescendants
    )
    # 2) 모든 Gprim 자손에 강제 바인딩 (referenced 자산의 내부 mesh 가 자체 바인딩
    #    을 가지고 있는 경우, 그것보다 우선시되도록 strongerThanDescendants)
    for descendant in Usd.PrimRange(prim):
        if descendant == prim:
            continue
        if descendant.IsA(UsdGeom.Gprim):
            UsdShade.MaterialBindingAPI.Apply(descendant)
            UsdShade.MaterialBindingAPI(descendant).Bind(
                material, bindingStrength=UsdShade.Tokens.strongerThanDescendants
            )


def unbind_material(stage, prim_path: str):
    """`bind_material` 의 역함수 — prim 및 그 안의 모든 Gprim 의 direct binding 제거.
    원래 바인딩이 없던 prim(빌드시 material 미지정 decal 등)을 '맨 mesh' 로 되돌릴 때 사용.
    (LED on 으로 입힌 material 을 떼어내 발광 전 상태로 복귀.)"""
    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        return
    if prim.HasAPI(UsdShade.MaterialBindingAPI):
        UsdShade.MaterialBindingAPI(prim).UnbindDirectBinding()
    for descendant in Usd.PrimRange(prim):
        if descendant == prim:
            continue
        if descendant.IsA(UsdGeom.Gprim) and descendant.HasAPI(UsdShade.MaterialBindingAPI):
            UsdShade.MaterialBindingAPI(descendant).UnbindDirectBinding()
