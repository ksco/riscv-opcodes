"""Generate the instruction decoder and formatter for Box64's RV64 DynaRec."""

import argparse
from dataclasses import dataclass
from pathlib import Path
from textwrap import indent

from .constants import arg_lut
from .resources import resource_root
from .shared_utils import create_inst_dict

PSEUDO_OPS = ("prefetch_i", "prefetch_r", "prefetch_w", "rdcycle", "rdtime", "rdinstret")
DIRECT_BRANCHES = {"jal", "beq", "bne", "blt", "bge", "bltu", "bgeu"}
FP_EXTENSIONS = {"rv_f", "rv_d", "rv64_f", "rv64_d"}
SKIP_FIELDS = {"imm12hi", "bimm12hi", "zimm6hi"}
SPLIT_FIELDS = {
    "imm12lo": ("(FX(opcode, 31, 25) << 5) | FX(opcode, 11, 7)", 12),
    "bimm12lo": ("(BX(opcode, 31) << 12) | (BX(opcode, 7) << 11) | (FX(opcode, 30, 25) << 5) | (FX(opcode, 11, 8) << 1)", 13),
    "jimm20": ("(BX(opcode, 31) << 20) | (FX(opcode, 19, 12) << 12) | (BX(opcode, 20) << 11) | (FX(opcode, 30, 21) << 1)", 21),
    "zimm6lo": ("(BX(opcode, 26) << 5) | FX(opcode, 19, 15)", 0),
}
VECTOR_FIELDS = {
    "vd": 0, "rd": 0, "vs3": 0, "vs2": 1, "vs1": 2, "rs1": 2,
    "simm5": 2, "zimm5": 2, "zimm6lo": 2, "vm": 3, "nf": 4,
}
THEAD_EXTENSIONS = """
rv_xtheadba rv_xtheadbb rv_xtheadbs rv_xtheadcondmov rv_xtheadmempair
rv_xtheadmemidx rv_xtheadfmemidx rv_xtheadmac rv_xtheadfmv
""".split()
STANDARD_EXTENSIONS = """
rv_a rv_d rv_f rv_i rv_m rv_v rv_zba rv_zbb rv_zbc rv_zicsr rv_zbs rv64_a
rv64_d rv64_f rv64_i rv64_m rv64_zba rv64_zbb rv64_zbs rv_zicond rv_zicbo
rv_zicntr rv_zifencei rv_zvbb rv_zvbc rv_zvkned rv_zvknha rv_zvknhb
""".split()

# Box64's legacy T-Head vector encodings take precedence over the RVV table.
THEAD_VECTOR_ENCODINGS = (
    ("vsetvli", "0x8000707f", "0x7057", "rd rs1 zimm11"),
    ("vluxei16_v", "0x1c00707f", "0xc005007", "vd vs2 rs1 vm nf"),
    ("vluxei32_v", "0x1c00707f", "0xc006007", "vd vs2 rs1 vm nf"),
    ("vluxei64_v", "0x1c00707f", "0xc007007", "vd vs2 rs1 vm nf"),
    ("vluxei8_v", "0x1c00707f", "0xc000007", "vd vs2 rs1 vm nf"),
    ("vsuxei16_v", "0x1c00707f", "0x1c005027", "vs3 vs2 rs1 vm nf"),
    ("vsuxei32_v", "0x1c00707f", "0x1c006027", "vs3 vs2 rs1 vm nf"),
    ("vsuxei64_v", "0x1c00707f", "0x1c007027", "vs3 vs2 rs1 vm nf"),
    ("vsuxei8_v", "0x1c00707f", "0x1c000027", "vs3 vs2 rs1 vm nf"),
    ("vfmv_s_f", "0xfff0707f", "0x36005057", "vd rs1"),
    ("vfmv_f_s", "0xfe0ff07f", "0x32001057", "rd vs2"),
    ("vfcvt_f_x_v", "0xfc0ff07f", "0x88019057", "vd vs2 vm"),
    ("vfcvt_f_xu_v", "0xfc0ff07f", "0x88011057", "vd vs2 vm"),
    ("vfcvt_rtz_x_f_v", "0xfc0ff07f", "0x88039057", "vd vs2 vm"),
    ("vfcvt_rtz_xu_f_v", "0xfc0ff07f", "0x88031057", "vd vs2 vm"),
    ("vfcvt_x_f_v", "0xfc0ff07f", "0x88009057", "vd vs2 vm"),
    ("vfcvt_xu_f_v", "0xfc0ff07f", "0x88001057", "vd vs2 vm"),
    ("vfwcvt_f_f_v", "0xfc0ff07f", "0x88061057", "vd vs2 vm"),
    ("vfwcvt_f_x_v", "0xfc0ff07f", "0x88059057", "vd vs2 vm"),
    ("vfwcvt_f_xu_v", "0xfc0ff07f", "0x88051057", "vd vs2 vm"),
    ("vfwcvt_rtz_x_f_v", "0xfc0ff07f", "0x88079057", "vd vs2 vm"),
    ("vfwcvt_rtz_xu_f_v", "0xfc0ff07f", "0x88071057", "vd vs2 vm"),
    ("vfwcvt_x_f_v", "0xfc0ff07f", "0x88049057", "vd vs2 vm"),
    ("vfwcvt_xu_f_v", "0xfc0ff07f", "0x88041057", "vd vs2 vm"),
    ("vfncvt_f_f_w", "0xfc0ff07f", "0x880a1057", "vd vs2 vm"),
    ("vfncvt_f_x_w", "0xfc0ff07f", "0x88099057", "vd vs2 vm"),
    ("vfncvt_f_xu_w", "0xfc0ff07f", "0x88091057", "vd vs2 vm"),
    ("vfncvt_rod_f_f_w", "0xfc0ff07f", "0x880a9057", "vd vs2 vm"),
    ("vfncvt_rtz_x_f_w", "0xfc0ff07f", "0x880b9057", "vd vs2 vm"),
    ("vfncvt_rtz_xu_f_w", "0xfc0ff07f", "0x880b1057", "vd vs2 vm"),
    ("vfncvt_x_f_w", "0xfc0ff07f", "0x88089057", "vd vs2 vm"),
    ("vfncvt_xu_f_w", "0xfc0ff07f", "0x88081057", "vd vs2 vm"),
    ("vfsqrt_v", "0xfc0ff07f", "0x8c001057", "vd vs2 vm"),
    ("vfclass_v", "0xfc0ff07f", "0x8c081057", "vd vs2 vm"),
    ("vadc_vim", "0xfe00707f", "0x42003057", "vd vs2 simm5"),
    ("vadc_vvm", "0xfe00707f", "0x42000057", "vd vs2 vs1"),
    ("vadc_vxm", "0xfe00707f", "0x42004057", "vd vs2 rs1"),
    ("vsbc_vvm", "0xfe00707f", "0x4a000057", "vd vs2 vs1"),
    ("vsbc_vxm", "0xfe00707f", "0x4a004057", "vd vs2 rs1"),
    ("vmv_x_s", "0xfe0ff07f", "0x32002057", "rd vs2"),
    ("vmv_s_x", "0xfff0707f", "0x36006057", "vd rs1"),
    ("vmsbf_m", "0xfc0ff07f", "0x5800a057", "vd vs2 vm"),
    ("vmsof_m", "0xfc0ff07f", "0x58012057", "vd vs2 vm"),
    ("vmsif_m", "0xfc0ff07f", "0x5801a057", "vd vs2 vm"),
    ("viota_m", "0xfc0ff07f", "0x58082057", "vd vs2 vm"),
    ("vcpop_m", "0xfc0ff07f", "0x58082057", "rd vs2 vm"),
    ("vfirst_m", "0xfc00707f", "0x54002057", "rd vs2 vm"),
    ("vext_x_v", "0xfe00707f", "0x32002057", "rd vs2 rs1"),
)


def register_bank(name, field, extension):
    if field.startswith("v"):
        return "vpr"
    if name in {"th_flrd", "th_fmv_hw_x"}:
        return "fpr" if field == "rd" else "gpr"
    if name == "th_fmv_x_hw":
        return "fpr" if field == "rs1" else "gpr"
    if name == "vext_x_v":
        return "vpr" if field == "rd" else "gpr"
    if extension in {"rv_v", "xtheadvector"}:
        return "fpr" if name == "vfmv_f_s" or (field == "rs1" and name.endswith(("_vf", "_vfm", "_s_f", "_v_f"))) else "gpr"
    if extension not in FP_EXTENSIONS:
        return "gpr"
    if name in {"fmv_d", "fmv_s"}:
        return "fpr"
    if name.startswith(("fclass", "flt", "feq", "fle")):
        return "gpr" if field == "rd" else "fpr"
    if name in {"fld", "flw", "fsd", "fsw"}:
        return "gpr" if field == "rs1" else "fpr"
    if name.startswith(("fcvt_", "fmv_")):
        return "fpr" if name.split("_")[1 if field == "rd" else 2] in {"s", "d"} else "gpr"
    return "fpr"


def operand(name, field, extension):
    msb, lsb = arg_lut[field]
    expr = f"FX(opcode, {msb}, {lsb})"
    if field in {"rd", "rs1", "rs2", "rs3", "vd", "vs1", "vs2", "vs3"}:
        return field, expr, "%s", [f"{register_bank(name, field, extension)}[a.{field}]"]
    if field in {"aq", "rl", "rm", "vm", "nf"}:
        return field, expr, "%s", [f"{field}[a.{field}]"]
    if field == "csr":
        return field, expr, "0x%x(%d)", ["(unsigned)a.csr", "a.csr"]
    if field in {"fm", "pred", "succ"}:
        return field, expr, "%u", [f"(unsigned)a.{field}"]
    if field in SPLIT_FIELDS:
        expr, width = SPLIT_FIELDS[field]
    elif name.startswith("prefetch_") and field == "imm12hi":
        expr, width = f"{expr} << 5", 12
    elif field in {"imm12", "simm5", "zthimm5"}:
        width = msb - lsb + 1
    elif field.startswith(("shamt", "imm", "zimm", "zthimm")):
        width = 0
    else:
        raise ValueError(f"No Box64 operand formatting for {field} in {name}")
    if width:
        expr = f"SIGN_EXTEND(({expr}), {width})"
    second_immediates = {"zthimm6_", "zthimm2"}
    if name == "vsetivli":
        second_immediates.add("zimm5")
    dest = "imm2" if field in second_immediates else "imm"
    return dest, expr, "0x%x(%d)", [f"(unsigned)a.{dest}", f"a.{dest}"]


GENERATED_COMMENT = """// SPDX-License-Identifier: MIT
/* Generated by the Box64 printer generator in ksco/riscv-opcodes.
 * Regenerate with python3 parse.py -box64 --output-dir PATH_TO_BOX64/src/dynarec/rv64
 */
"""

SOURCE_PREAMBLE = """#include <inttypes.h>
#include <stdio.h>

#include "rv64_printer.h"
#include "debug.h"

static const char gpr[32][9] = {
    "zero", "ra", "sp", "gp", "tp", "t0", "t1", "t2", "rbp_s0", "rsp_s1", "rdi_a0", "rsi_a1",
    "rdx_a2", "rcx_a3", "r8_a4", "r9_a5", "rax_a6", "x7_a7", "r12_s2", "r13_s3", "r14_s4", "r15_s5",
    "rip_s6", "flags_s7", "rbx_s8", "emu_s9", "r10_s10", "r11_s11", "t3", "t4", "t5", "t6",
};
static const char fpr[32][5] = {
    "f0", "f1", "f2", "f3", "f4", "f5", "f6", "f7", "f8", "f9", "f10", "f11", "f12", "f13", "f14",
    "f15", "f16", "f17", "f18", "f19", "f20", "f21", "f22", "f23", "f24", "f25", "f26", "f27",
    "f28", "f29", "f30", "f31",
};
static const char vpr[32][4] = {
    "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14",
    "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27",
    "v28", "v29", "v30", "v31",
};
static const char vm[2][5] = {"v0.t", "none"};
static const char aq[4][5] = {"none", "aq"};
static const char rl[4][5] = {"none", "rl"};
static const char rm[8][4] = {"rne", "rtz", "rdn", "rup", "rmm", "n/a", "n/a", "dyn"};
static const char nf[8][4] = {"1", "2", "3", "4", "5", "6", "7", "8"};

#define BX(v, b)         (((v) >> (b)) & 1)
#define FX(v, high, low) (((v) >> (low)) & ((1U << ((high) - (low) + 1)) - 1))

static int32_t sign_extend(uint32_t value, unsigned bits)
{
    uint32_t sign = 1U << (bits - 1);
    return (int32_t)(value ^ sign) - (int32_t)sign;
}

#define SIGN_EXTEND(value, bits) sign_extend(value, bits)
"""


@dataclass(frozen=True)
class Instruction:
    name: str
    extension: str
    mask: str
    match: str
    fields: tuple[str, ...]
    guard: str = ""

    @property
    def opcode(self):
        prefix = "RV64_XTHEADVECTOR_" if self.extension == "xtheadvector" else "RV64_"
        return prefix + self.name.upper()

    @property
    def condition(self):
        condition = f"(opcode & {self.mask}) == {self.match}"
        if self.guard:
            condition += f" && {self.guard}"
        return condition


ALIASES = (
    Instruction("nop", "alias", "0xffffffff", "0x13", ()),
    Instruction("mv", "alias", "0xfff0707f", "0x13", ("rd", "rs1")),
    Instruction("fmv_d", "rv_d", "0xfe00707f", "0x22000053", ("rd", "rs1"),
                "FX(opcode, 19, 15) == FX(opcode, 24, 20)"),
    Instruction("fmv_s", "rv_f", "0xfe00707f", "0x20000053", ("rd", "rs1"),
                "FX(opcode, 19, 15) == FX(opcode, 24, 20)"),
)


def instruction_fields(name, instr, extension):
    fields = instr["variable_fields"]
    if name == "vsetvli":
        return "rd", "rs1", "zimm11"
    if name == "vsetivli":
        return "rd", "zimm5", "zimm10"
    if name == "vsetvl":
        return "rd", "rs1", "rs2"
    if extension == "rv_v" and "rs1" in fields and (int(instr["match"], 16) & 0x7f) in {0x07, 0x27}:
        order = ["vd", "vs3", "rs1", "vs2", "rs2", "vm", "nf"]
        fields = sorted(fields, key=order.index)
    elif extension == "rv_v" or extension.startswith("rv_zv"):
        fields = sorted(fields, key=lambda f: VECTOR_FIELDS[f] if f not in SKIP_FIELDS else -1)
    elif "imm12lo" in fields:
        fields = ["rs2", "rs1", "imm12lo"]
    elif "csr" in fields:
        fields = ["rd", "csr", "rs1" if "rs1" in fields else "zimm5"]
    return tuple(field for field in fields if field not in SKIP_FIELDS or name.startswith("prefetch_"))


def load_instructions(extensions):
    for extension in extensions:
        if not (resource_root() / "extensions" / extension).is_file():
            raise SystemExit(f"Unknown RISC-V extension: {extension}")
    instructions = create_inst_dict(extensions, include_pseudo_ops=list(PSEUDO_OPS))
    result = []
    for name in sorted(instructions, key=lambda name: (name not in PSEUDO_OPS, name)):
        instr = instructions[name]
        extension = min(instr["extension"])
        fields = instruction_fields(name, instr, extension)
        result.append(Instruction(name, extension, instr["mask"], instr["match"], fields))
    return result


def format_vset(instruction, buf_size):
    name = instruction.name
    if instruction.extension == "xtheadvector":
        return [
            'static const char* const lmul[] = {"m1", "m2", "m4", "m8"};',
            'static const char* const sew[] = {"e8", "e16", "e32", "e64", "reserved", "reserved", "reserved", "reserved"};',
            f'snprintf(buff, {buf_size}, "%-15s %s, %s, %s, %s", "VSETVLI", gpr[a.rd], gpr[a.rs1],',
            '         sew[(a.imm >> 2) & 7], lmul[a.imm & 3]);',
        ]
    avl = "a.imm2" if name == "vsetivli" else "gpr[a.rs1]"
    fmt = "%d" if name == "vsetivli" else "%s"
    return [
        'static const char* const lmul[] = {"m1", "m2", "m4", "m8", "reserved", "mf8", "mf4", "mf2"};',
        'static const char* const sew[] = {"e8", "e16", "e32", "e64", "reserved", "reserved", "reserved", "reserved"};',
        f'snprintf(buff, {buf_size}, "%-15s %s, {fmt}, %s, %s, %s, %s", "{name.upper()}", gpr[a.rd], {avl},',
        '         sew[(a.imm >> 3) & 7], lmul[a.imm & 7], a.imm & 64 ? "ta" : "tu", a.imm & 128 ? "ma" : "mu");',
    ]


def format_instruction(instruction, buf_size):
    name = instruction.name
    if name in {"vsetvli", "vsetivli"}:
        return format_vset(instruction, buf_size)
    formats, args = [], []
    if name not in {"fence", "fence_i"}:
        for field in instruction.fields:
            _, _, fmt, values = operand(name, field, instruction.extension)
            formats.append(fmt)
            args.extend(values)
    mnemonic = name.upper().replace("_", ".")
    fmt = "%-15s" + (" " + ", ".join(formats) if formats else "")
    operands = ", " + ", ".join(args) if args else ""
    line = f'snprintf(buff, {buf_size}, "{fmt}", "{mnemonic}"{operands});'
    if name in DIRECT_BRANCHES:
        return [
            "int len = " + line,
            f"if (len >= 0 && (size_t)len < {buf_size})",
            f'    snprintf(buff + len, {buf_size} - len, " # %+di(0x%" PRIxPTR ")", a.imm >> 2, addr + (uintptr_t)a.imm);',
        ]
    return [line]


def decode_fields(instruction, target, fields):
    lines = []
    for field in fields:
        dest, expr, _, _ = operand(instruction.name, field, instruction.extension)
        lines.append(f"{target}.{dest} = {expr};")
    return lines


def decode_instruction(instruction):
    fields = instruction.fields
    if instruction.name in {"fmv_d", "fmv_s"}:
        fields += ("rs2",)
    return "\n".join([
        f"if ({instruction.condition}) {{",
        f"    insn->op = {instruction.opcode};",
        *[f"    {line}" for line in decode_fields(instruction, "insn->fields", fields)],
        "    return;",
        "}",
    ])


def print_decoder(extensions):
    for instruction in load_instructions(extensions):
        mnemonic = instruction.name.upper().replace("_", ".")
        fields = () if instruction.name in {"fence", "fence_i"} else instruction.fields
        body = decode_fields(instruction, "a", fields) + format_instruction(instruction, "sizeof(buff)")
        print(f"// {instruction.extension:>7}, {mnemonic}")
        print(f"if ({instruction.condition}) {{")
        print(indent("\n".join(body), "    "))
        print("    return buff;\n}\n")


def generate_header(instructions):
    enum = "".join(f"    {instruction.opcode},\n" for instruction in instructions)
    return GENERATED_COMMENT + """
#ifndef _RV64_PRINTER_H_
#define _RV64_PRINTER_H_

#include <stddef.h>
#include <stdint.h>

typedef enum {
    RV64_UNKNOWN,
""" + enum + """} rv64_opcode_t;

typedef struct {
    uint8_t rd, rs1, rs2, rs3;
    uint8_t vd, vs1, vs2, vs3;
    uint8_t aq, rl, vm, rm, nf;
    uint8_t fm, pred, succ;
    uint16_t csr;
    int32_t imm, imm2;
} rv64_fields_t;

typedef struct {
    uint32_t encoding;
    rv64_opcode_t op;
    rv64_fields_t fields;
} rv64_insn_t;

void rv64_disasm_one(uint32_t opcode, rv64_insn_t* insn);
void rv64_insn_to_str(const rv64_insn_t* insn, uintptr_t addr, char* buff, size_t buf_size);
const char* rv64_print(uint32_t opcode, uintptr_t addr);

#endif // _RV64_PRINTER_H_
"""


def generate_source(thead, thead_vector, standard):
    scalar_guard = (
        "cpuext.xtheadba || cpuext.xtheadbb || cpuext.xtheadbs || cpuext.xtheadcondmov ||\n"
        "    cpuext.xtheadmempair || cpuext.xtheadmemidx || cpuext.xtheadfmemidx ||\n"
        "    cpuext.xtheadmac || cpuext.xtheadfmv"
    )
    sections = []
    for instructions, guard in ((thead, scalar_guard), (thead_vector, "cpuext.xtheadvector"), ((*ALIASES, *standard), "")):
        body = "\n".join(map(decode_instruction, instructions))
        if guard:
            body = f"if ({guard}) {{\n{indent(body, '    ')}\n}}"
        sections.append(indent(body, "    "))
    decoder = "\n\n".join(sections)

    formatter = []
    for instruction in (*thead, *thead_vector, *ALIASES, *standard):
        body = indent("\n".join(format_instruction(instruction, "buf_size")), "        ")
        formatter.append(f"    case {instruction.opcode}: {{\n{body}\n        return;\n    }}")
    cases = "\n".join(formatter)

    return GENERATED_COMMENT + "\n" + SOURCE_PREAMBLE + """
void rv64_disasm_one(uint32_t opcode, rv64_insn_t* insn)
{
    *insn = (rv64_insn_t){.encoding = opcode};
""" + decoder + """
}

void rv64_insn_to_str(const rv64_insn_t* insn, uintptr_t addr, char* buff, size_t buf_size)
{
    const rv64_fields_t a = insn->fields;
    switch (insn->op) {
""" + cases + """
    default:
        snprintf(buff, buf_size, "%08X ???", __builtin_bswap32(insn->encoding));
        return;
    }
}

const char* rv64_print(uint32_t opcode, uintptr_t addr)
{
    static char buff[200];
    rv64_insn_t insn;
    rv64_disasm_one(opcode, &insn);
    rv64_insn_to_str(&insn, addr, buff, sizeof(buff));
    return buff;
}
"""


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__, prog="parse.py -box64")
    parser.add_argument("--output-dir", type=Path, help="Write rv64_printer.c and rv64_printer.h")
    parser.add_argument("extensions", nargs="*", help="Extensions for a decoder fragment on stdout")
    args = parser.parse_args(argv)
    if args.output_dir is None:
        if not args.extensions:
            parser.error("Specify --output-dir or a list of extensions")
        print_decoder(args.extensions)
        return
    if args.extensions:
        parser.error("--output-dir uses Box64's built-in extension lists")

    thead = load_instructions(THEAD_EXTENSIONS)
    thead_vector = [Instruction(name, "xtheadvector", mask, match, tuple(fields.split()))
                    for name, mask, match, fields in THEAD_VECTOR_ENCODINGS]
    standard = load_instructions(STANDARD_EXTENSIONS)
    instructions = (*thead, *thead_vector, *ALIASES, *standard)
    source = generate_source(thead, thead_vector, standard)
    header = generate_header(instructions)
    (args.output_dir / "rv64_printer.c").write_text(source, encoding="utf-8")
    (args.output_dir / "rv64_printer.h").write_text(header, encoding="utf-8")
