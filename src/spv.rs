//! Minimal hand-assembled SPIR-V 1.0 shaders (no GLSL compiler needed).
//!
//! Vertex shader:   layout(location=0) in vec2 pos; in vec4 color; out vec4 vcolor;
//!                  gl_Position = vec4(pos, 0, 1); vcolor = color;
//! Fragment shader: in vec4 vcolor; out vec4 outColor; outColor = vcolor;
//!
//! Both are tiny pass-through shaders: the CPU already emits NDC positions and
//! per-vertex RGBA colours from the Canvas tessellator.

fn inst(opcode: u32, operands: &[u32]) -> Vec<u32> {
    let mut v = Vec::with_capacity(operands.len() + 1);
    v.push((((operands.len() + 1) as u32) << 16) | opcode);
    v.extend_from_slice(operands);
    v
}

const NAME_MAIN: [u32; 2] = [0x6e69_616d, 0x0000_0000]; // "main\0"

fn header(bound: u32) -> Vec<u32> {
    vec![0x0723_0203, 0x0001_0000, 0, bound, 0]
}

pub fn vertex_spirv() -> Vec<u32> {
    // IDs
    let void = 1u32;
    let fnty = 2;
    let f32t = 3;
    let v2 = 4;
    let v4 = 5;
    let ptr_in_v2 = 6;
    let ptr_in_v4 = 7;
    let ptr_out_v4 = 8;
    let ptr_out_v4_pos = 9;
    let main = 10;
    let label = 11;
    let pos = 12;
    let color = 13;
    let outcolor = 14;
    let outpos = 15;
    let zero = 16;
    let one = 17;
    let ldpos = 18;
    let ldcol = 19;
    let px = 20;
    let py = 21;
    let pos4 = 22;

    let mut m = header(23);
    m.extend(inst(17, &[1])); // OpCapability Shader
    m.extend(inst(14, &[0, 1])); // OpMemoryModel Logical GLSL450
    // OpEntryPoint Vertex %main "main" %pos %color %outcolor %outpos
    m.extend(inst(
        15,
        &[
            0,
            main,
            NAME_MAIN[0],
            NAME_MAIN[1],
            pos,
            color,
            outcolor,
            outpos,
        ],
    ));
    // Decorations
    m.extend(inst(71, &[pos, 30, 0])); // Location 0
    m.extend(inst(71, &[color, 30, 1])); // Location 1
    m.extend(inst(71, &[outcolor, 30, 0])); // Location 0
    m.extend(inst(71, &[outpos, 11, 0])); // BuiltIn Position
    // Types
    m.extend(inst(19, &[void])); // OpTypeVoid
    m.extend(inst(33, &[fnty, void])); // OpTypeFunction
    m.extend(inst(22, &[f32t, 32])); // OpTypeFloat
    m.extend(inst(23, &[v2, f32t, 2])); // OpTypeVector vec2
    m.extend(inst(23, &[v4, f32t, 4])); // OpTypeVector vec4
    m.extend(inst(32, &[ptr_in_v2, 1, v2])); // OpTypePointer Input vec2
    m.extend(inst(32, &[ptr_in_v4, 1, v4])); // OpTypePointer Input vec4
    m.extend(inst(32, &[ptr_out_v4, 3, v4])); // OpTypePointer Output vec4
    m.extend(inst(32, &[ptr_out_v4_pos, 3, v4]));
    // Constants
    m.extend(inst(43, &[f32t, zero, 0x0000_0000]));
    m.extend(inst(43, &[f32t, one, 0x3f80_0000]));
    // Variables
    m.extend(inst(59, &[ptr_in_v2, pos, 1]));
    m.extend(inst(59, &[ptr_in_v4, color, 1]));
    m.extend(inst(59, &[ptr_out_v4, outcolor, 3]));
    m.extend(inst(59, &[ptr_out_v4_pos, outpos, 3]));
    // Function
    m.extend(inst(54, &[void, main, 0, fnty])); // OpFunction
    m.extend(inst(248, &[label])); // OpLabel
    m.extend(inst(61, &[v2, ldpos, pos])); // OpLoad pos
    m.extend(inst(61, &[v4, ldcol, color])); // OpLoad color
    m.extend(inst(81, &[f32t, px, ldpos, 0])); // OpCompositeExtract x
    m.extend(inst(81, &[f32t, py, ldpos, 1])); // OpCompositeExtract y
    m.extend(inst(80, &[v4, pos4, px, py, zero, one])); // OpCompositeConstruct
    m.extend(inst(62, &[outpos, pos4])); // OpStore gl_Position
    m.extend(inst(62, &[outcolor, ldcol])); // OpStore vcolor
    m.extend(inst(253, &[])); // OpReturn
    m.extend(inst(56, &[])); // OpFunctionEnd
    m
}

pub fn fragment_spirv() -> Vec<u32> {
    let void = 1u32;
    let fnty = 2;
    let f32t = 3;
    let v4 = 4;
    let ptr_in_v4 = 5;
    let ptr_out_v4 = 6;
    let main = 7;
    let label = 8;
    let incolor = 9;
    let outcolor = 10;
    let ldcol = 11;

    let mut m = header(12);
    m.extend(inst(17, &[1])); // OpCapability Shader
    m.extend(inst(14, &[0, 1])); // OpMemoryModel Logical GLSL450
    // OpEntryPoint Fragment %main "main" %incolor %outcolor
    m.extend(inst(
        15,
        &[4, main, NAME_MAIN[0], NAME_MAIN[1], incolor, outcolor],
    ));
    m.extend(inst(16, &[main, 7])); // OpExecutionMode OriginUpperLeft
    m.extend(inst(71, &[incolor, 30, 0])); // Location 0
    m.extend(inst(71, &[outcolor, 30, 0])); // Location 0
    m.extend(inst(19, &[void]));
    m.extend(inst(33, &[fnty, void]));
    m.extend(inst(22, &[f32t, 32]));
    m.extend(inst(23, &[v4, f32t, 4]));
    m.extend(inst(32, &[ptr_in_v4, 1, v4]));
    m.extend(inst(32, &[ptr_out_v4, 3, v4]));
    m.extend(inst(59, &[ptr_in_v4, incolor, 1]));
    m.extend(inst(59, &[ptr_out_v4, outcolor, 3]));
    m.extend(inst(54, &[void, main, 0, fnty]));
    m.extend(inst(248, &[label]));
    m.extend(inst(61, &[v4, ldcol, incolor]));
    m.extend(inst(62, &[outcolor, ldcol]));
    m.extend(inst(253, &[]));
    m.extend(inst(56, &[]));
    m
}
