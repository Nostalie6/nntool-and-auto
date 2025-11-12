# Copyright (C) 2021, 2022  GreenWaves Technologies, SAS

# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as
# published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version.

# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.

# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

import itertools
import logging
import math
import re
from typing import TYPE_CHECKING

import numpy as np
#pylint: disable=no-name-in-module
from bfloat16 import bfloat16

from nntool.generation.at_types.constant_info import ConstantInfo
from nntool.generation.at_types.gen_ctrl import GenCtrl
from nntool.generation.at_types.tc_arg_info import GlobalArgInfo
from nntool.generation.bindings import (CommentBindingList, GNodeArgEdge,
                                        GNodeArgNode, NodeBindingList)
from nntool.generation.code_block import CodeBlock
from nntool.generation.generators.general.autotiler_kernel import \
    NewAutoTilerKernel
from nntool.generation.generators.general.gen_ctrl_utils import get_argdtype
from nntool.generation.generators.generator_base import (GeneratorBase, ktype,
                                                         paramstype)
from nntool.generation.helpers.gen_constant import gen_constant
from nntool.graph.types import TreeEnsembleClassifierNode
from nntool.quantization.qtype import QType

if TYPE_CHECKING:
    from nntool.generation.code_generator import CodeGenerator

LOG = logging.getLogger(__name__)


ARGS = [
    ("[[[IN_TYPE]]] * __restrict__",  "In"),
    ("unsigned short",  "NumTrees"),
    ("unsigned short",  "NumInputs"),
    ("unsigned short",  "NumFeatures"),
    ("unsigned short",  "NumClasses"),
    ("void * __restrict__",  "TreeOffsets"),
    ("void * __restrict__",  "Nodes"),
    ("[[[OUT_TYPE]]] * __restrict__",  "Scores"),
    ("[[[ACCUM_TYPE]]] * __restrict__",  "ScoresAccum"),
    ("[[[IN_TYPE]]] * __restrict__",  "Bases"),
    ("short * __restrict__",  "Classes")
]

CCMP_OPS = {
    'BRANCH_LEQ': '<=',
    'BRANCH_LT': '<',
    'BRANCH_GTE': '>=',
    'BRANCH_GT': '>',
    'BRANCH_EQ': '==',
    'BRANCH_NEQ': '!='
}

CCMP_IDX = {
    'BRANCH_LEQ': 0,
    'BRANCH_LT': 1,
    'BRANCH_GTE': 2,
    'BRANCH_GT': 3,
    'BRANCH_EQ': 4,
    'BRANCH_NEQ': 5
}

TEMPLATE_KER_TREEPAR = """
void [[[KNAME]]](KerTreeClassifier_[[[IN_TYPE_SIG]]]_T *Arg)
{
[[[INDENT]]]
int Log=[[[LOG]]];

[[[IN_TYPE]]] * __restrict__ Inp = Arg->In;
unsigned int NumTrees = Arg->NumTrees, NumClasses = Arg->NumClasses, NumFeatures = Arg->NumFeatures;
>>MULTI_INPUT>>
int LogInput = 1;
unsigned int NumInputs = Arg->NumInputs;
<<MULTI_INPUT<<

int SlaveCores = gap_ncore() - 1;
unsigned int CoreId = gap_coreid(), ChunkCell = ChunkSize(NumTrees), First = CoreId*ChunkCell, Last  = Min(First+ChunkCell, NumTrees), Iter = Max(0, Last-First);
>>NOT SYNC_SCORES>>
[[[ACCUM_TYPE]]] * Scores = (CoreId>0)?(&Arg->ScoresAccum[(CoreId-1) * NumClasses]):(Arg->Scores);
>>MULTI_INPUT>>
if (Log) printf("%d: Set %x Scores %x ScoresAccum %x Off %d\\n", CoreId, Scores, Arg->Scores, Arg->ScoresAccum, CoreId * NumClasses * NumInputs);
>>ELSE>>
if (Log) printf("%d: Set %x Scores %x ScoresAccum %x Off %d\\n", CoreId, Scores, Arg->Scores, Arg->ScoresAccum, CoreId * NumClasses);
<<MULTI_INPUT<<
>>ELSE>>
[[[ACCUM_TYPE]]] * Scores = Arg->Scores;
<<NOT SYNC_SCORES<<

>>MULTI_INPUT>>
for (int InputIdx=0; InputIdx<NumInputs; InputIdx++) {
[[[INDENT]]]
if (Log&&LogInput==InputIdx)
>>ELSE>>
if (Log)
<<MULTI_INPUT<<
    printf("%d: inp %x\\n", CoreId, Inp);

>>SYNC_SCORES>>
if (CoreId==0) {
[[[INDENT]]]
<<SYNC_SCORES<<
>>HAS_BASES>> 
for (int Idx=0; Idx<NumClasses; Idx++) Scores[Idx] = ([[[ACCUM_TYPE]]])Arg->Bases[Idx];
>>ELSE>>
for (int Idx=0; Idx<NumClasses; Idx++) Scores[Idx] = (([[[ACCUM_TYPE]]])0.0f);
<<HAS_BASES<<
>>SYNC_SCORES>>
[[[DEINDENT]]]
}
gap_waitbarrier(0);
<<SYNC_SCORES<<

for (int CurTree = First; CurTree < Last; CurTree++) {
    KerTreeClassifierNode_[[[IN_TYPE]]]_T * Node = ((KerTreeClassifierNode_[[[IN_TYPE_SIG]]]_T *) Arg->Nodes) + ((unsigned int *)Arg->TreeOffsets)[CurTree];
    while (Node->TrueOffset) {
>>CMP_OPER>>
        int Cmp = Inp[Node->Index] [[[CMP_OPER]]] Node->Value;
>>ELSE>>
        int Cmp;
        switch (Node->Index&0x7) {
            case 0:
                Cmp = Inp[Node->Index>>3] <= Node->Value;
                break;
            case 1:
                Cmp = Inp[Node->Index>>3] < Node->Value;
                break;
            case 2:
                Cmp = Inp[Node->Index>>3] >= Node->Value;
                break;
            case 3:
                Cmp = Inp[Node->Index>>3] > Node->Value;
                break;
            case 4:
                Cmp = Inp[Node->Index>>3] == Node->Value;
                break;
            case 5:
                Cmp = Inp[Node->Index>>3] != Node->Value;
                break;
            default:
                Cmp=0;
                break;
        }
<<CMP_OPER<<
>>MULTI_INPUT>>
        if (Log&&LogInput==InputIdx)
>>ELSE>>
        if (Log)
<<MULTI_INPUT<<
            printf("%d: TREE: %d NODE [%d] %f <= %f %d\\n", CoreId, CurTree, Node->Index, Inp[Node->Index], Node->Value, Cmp);
        Node += Node->TrueOffset * Cmp + Node->FalseOffset * !Cmp;
    }
    while(1) {
>>MULTI_INPUT>>
        if (Log&&LogInput==InputIdx)
>>ELSE>>
        if (Log)
<<MULTI_INPUT<<
            printf("%d: TREE: %d LEAF [%d] %f + %f\\n", CoreId, CurTree, Node->Index, Scores[Node->Index], Node->Value);
>>SYNC_SCORES>>
        gap_cl_critical_enter();
<<SYNC_SCORES<<
        Scores[Node->Index] += ([[[ACCUM_TYPE]]])Node->Value;
>>SYNC_SCORES>>
        gap_cl_critical_exit();
<<SYNC_SCORES<<
        if (!Node->FalseOffset) break;
        Node += Node->FalseOffset;
    }
}
>>MULTI_INPUT>>
>>SYNC_SCORES>>
Scores += NumClasses;
>>ELSE>>
Scores += (CoreId==0)?NumClasses:NumClasses * SlaveCores;
<<SYNC_SCORES<<
Inp += NumFeatures;
[[[DEINDENT]]]
}
<<MULTI_INPUT<<
gap_waitbarrier(0);
if (CoreId == 0) {
    Scores = Arg->Scores;
>>NOT SYNC_SCORES>>
    [[[ACCUM_TYPE]]] * ScoresAccum = Arg->ScoresAccum;
<<NOT SYNC_SCORES<<
>>MULTI_INPUT>>
    for (int InputIdx=0; InputIdx<NumInputs; InputIdx++) {
[[[INDENT]]]
<<MULTI_INPUT<<
>>NOT SYNC_SCORES>>
    for (int CoreIdx=0; CoreIdx<SlaveCores; CoreIdx++) {
>>BINARY_CLASS>>
        // Only evaluate sum in positive case for binary tree
        for (int ClassIdx=1; ClassIdx<2; ClassIdx++) {
            ScoresAccum++;
>>ELSE>>
        for (int ClassIdx=0; ClassIdx<NumClasses; ClassIdx++) {
<<BINARY_CLASS<<
>>MULTI_INPUT>>
            if (Log&&LogInput==InputIdx)
                printf("ACCUM inp %d core %d class %d %f + %f\\n", InputIdx, CoreIdx+1, ClassIdx, Scores[ClassIdx], *ScoresAccum);
>>ELSE>>
            if (Log)
                printf("ACCUM core %d class %d %f + %f\\n", CoreIdx+1, ClassIdx, Scores[ClassIdx], *ScoresAccum);
<<MULTI_INPUT<<
            Scores[ClassIdx] += *ScoresAccum++;
        }
    }
<<NOT SYNC_SCORES<<
>>BINARY_CLASS>>
>>POS_WEIGHTS>>
    // Positive weights case - Negative score is 1 - pos
    Scores[0] += ([[[ACCUM_TYPE]]])1.0f - Scores[1];
>>ELSE>>
    // Positive and negative weights case - Negative score is -pos
    Scores[0] += -Scores[1];
<<POS_WEIGHTS<<
<<BINARY_CLASS<<
>>FIXED_POINT>>
    [[[OUT_TYPE]]] * ScoresFixed = Arg->ScoresFixed[InputIdx * NumClasses];
    unsigned char Scale = Args->Scale;
    unsigned char Norm = Args->Norm;
    for (int ClassIdx = 0; ClassIdx<NumClasses; ClassIdx++)
        ScoresFixed[ClassIdx] = (OUT_TYPE) gap_clip(AT_NORM(Scores[ClassIdx] * Scale, Norm), [[[OUT_TYPE_BITS]]]);
<<FIXED_POINT<<
>>HAS_CLASSES>>

>>BINARY_CLASS>>
>>POS_WEIGHTS>>
    // Positive weights case - class threshold is 0.5
    int TopClass = (Scores[1] > ([[[ACCUM_TYPE]]])0.5f)?1:0;
>>ELSE>>
    // Positive and negative weights case - class threshold is 0
    int TopClass = (Scores[1] > ([[[ACCUM_TYPE]]])0.0f)?1:0;
<<POS_WEIGHTS<<
>>ELSE>>
    [[[ACCUM_TYPE]]] TopScore = 0;
    int TopClass = 0;
    for (int ClassIdx = 0; ClassIdx<NumClasses; ClassIdx++)
        if (Scores[ClassIdx]>TopScore) { TopScore = Scores[ClassIdx]; TopClass = ClassIdx; }
<<BINARY_CLASS<<

>>MULTI_INPUT>>
    Arg->Classes[InputIdx] = (short int)TopClass;
>>ELSE>>
    *Arg->Classes = (short int)TopClass;
<<MULTI_INPUT<<
<<HAS_CLASSES<<
>>MULTI_INPUT>>
    Scores += NumClasses;
[[[DEINDENT]]]
    }
<<MULTI_INPUT<<
}
[[[DEINDENT]]]
}
"""

TEMPLATE_GENERATOR = """
typedef enum {
    TREE_ENSEMBLE_OUTPUT_CLASSES = 1<<0,
    TREE_ENSEMBLE_OUTPUT_SCORES = 1<<1,
    TREE_ENSEMBLE_INPUT_BASES = 1<<2,
    TREE_ENSEMBLE_SYNC = 1<<3
} TreeEnsembleClassifierOpts_T;

int CNN_TreeEnsembleClassifier_f16(
    char *Name,
    char *KerName,

    CNN_GenControl_T *Ctrl,

    int ArgDType,
    int NumInputs,
    int NumFeatures,
    int NumClasses,
    int NumTrees,
    int NumNodes,
    TreeEnsembleClassifierOpts_T Opts
)
{

    Kernel_T *Kernel = 0;
    int TreePar = NumInputs < 8 || NumTrees > NumInputs;
    int LayerOp = 0, LayerBandwidth = 0;
    int OutputScores = Opts&TREE_ENSEMBLE_OUTPUT_SCORES;
    int OutputClasses = Opts&TREE_ENSEMBLE_OUTPUT_CLASSES;
    int InputBases = Opts&TREE_ENSEMBLE_INPUT_BASES;
    int Sync = Opts&TREE_ENSEMBLE_SYNC;
    int KerChoice = 0;
    int Log=1;

    Object_Type_T ScoresOType = (OutputScores)?(O_OUT|O_DB):(O_BUFF|O_ONETILE);

    while (!Kernel) {
        if (Log) {
            GenTilingDebug("CNN_TreeEnsembleClassifier_f16: %s %s\\n", Name, (TreePar)?"Paralelize Trees":"Paralelize Inputs");
            GenTilingDebug("In  	 => Inputs:  %4d, Features: %4d\\n", NumInputs, NumFeatures);
            GenTilingDebug("Trees    => Count:   %4d, Nodes:    %4d\\n", NumTrees, NumNodes);
            GenTilingDebug("Out 	 => Outputs: %4d, Classes:  %4d%s%s\\n", NumInputs, NumClasses, OutputScores?" Scores":"", OutputClasses?" Classes":"");
            GenTilingDebug("Nb Oper : %lld\\n", LayerOp);
        }
        if (KerChoice==0) {
        	CKernel_Arg_T **KCArgs = AllocateCArgs(3 + ((InputBases)?1:0) + ((OutputScores)?1:0) + ((OutputClasses)?1:0));
            int Ca=0;
            KCArgs[Ca++] = TCArg(CNN_ArgDataTypeExplicit(2,1,1,ArgDType),       "In");
            KCArgs[Ca++] = TCArg(CNN_ArgDataType(4,1,1),                        "Trees");
            KCArgs[Ca++] = TCArg(CNN_ArgDataTypeUns(1,1,1),                     "Nodes");
            if (InputBases)
                KCArgs[Ca++] = TCArg(CNN_ArgDataTypeExplicit(2,1,1,ArgDType),   "Bases");
            if (OutputScores)
                KCArgs[Ca++] = TCArg(CNN_ArgDataTypeExplicit(2,1,1,ArgDType),   "Scores");
            if (OutputClasses)
                KCArgs[Ca++] = TCArg(CNN_ArgDataType(2,1,1),                    "Classes");

            Object_T **KKArgs = AllocateKerArgs(4+((Sync)?0:1)+((OutputClasses)?1:0)+((InputBases)?1:0));
            int Ka=0;
            KKArgs[Ka++] = KerArg("In",         KerArgSpace(1,KER_ITER_D0),     O_IN|O_DB,            1, 1, 2 * NumFeatures,        0, 0, 0, "In");
            KKArgs[Ka++] = KerArg("Trees",      KerArgSpace(1,KER_ITER_D2),     O_BUFF|O_IN|O_NTILED, 1, 1, 4 * NumTrees,           0, 0, 0, "Trees");
            KKArgs[Ka++] = KerArg("Nodes",      KerArgSpace(1,KER_ITER_D1),     O_BUFF|O_IN|O_NTILED, 1, 1, [[TREE_STRUCT_SIZE]],   0, 0, 0, "Nodes");
            if (InputBases)
                KKArgs[Ka++] = KerArg("Bases",  KerArgSpace(1,KER_ITER_D2),     O_BUFF|O_IN|O_NTILED, 1, 1, 2 * NumClasses,         0, 0, 0, "Bases");
            KKArgs[Ka++] = KerArg("Scores",     KerArgSpace(1,KER_ITER_D0),     ScoresOType,          1, 1, 2 * NumClasses,         0, 0, 0, (OutputScores)?"Scores":0);
            if (!Sync)
                KKArgs[Ka++] = KerArg("ScoresAccum",KerArgSpace(1,KER_ITER_D0),     (O_BUFF|O_ONETILE),   1, 1, 2 * NumClasses * 7,     0, 0, 0, 0);
            if (OutputClasses)
                KKArgs[Ka++] = KerArg("Classes",KerArgSpace(1,KER_ITER_D0),     O_OUT|O_DB,           1, 1, 2,                      0, 0, 0, "Classes");

            ArgBindingDescr_T ** Bindings = AllocateBindings(11);
            int Bi=0;
            Bindings[Bi++] = K_Arg("In", KER_ARG_TILE);
            Bindings[Bi++] = Imm(NumTrees);
            Bindings[Bi++] = K_ArgPar("In", KER_ARG_PARTILE_SIZE, KER_ITER_D0);
            Bindings[Bi++] = Imm(NumFeatures);
            Bindings[Bi++] = Imm(NumClasses);
            Bindings[Bi++] = K_Arg("Trees", KER_ARG_TILE);
            Bindings[Bi++] = K_Arg("Nodes", KER_ARG_TILE);
            Bindings[Bi++] = K_Arg("Scores", KER_ARG_TILE);
            Bindings[Bi++] = (Sync)?AT_IGNORE_ARG_BINDING:K_Arg("ScoresAccum", KER_ARG_TILE);
            Bindings[Bi++] = (InputBases)?K_Arg("Bases", KER_ARG_TILE):AT_IGNORE_ARG_BINDING;
            Bindings[Bi++] = OutputClasses?K_Arg("Classes", KER_ARG_TILE):Imm(0);

            AT_SetKernelCtrl(AT_KERNEL_NOSOLUTION_ERROR, AT_OPT_ON);
            Kernel = UserKernel(Name,
                KernelIterSpace(3, IterParSpace(KER_ITER_D0, NumInputs, 1), IterParSpace(KER_ITER_D1, NumNodes, NumNodes), IterParSpace(KER_ITER_D2, 1, 1)),
                TILE_HOR,
                KCArgs,
                Calls(1,
                    Call(KerName, LOC_D2, Bindings)
                ),
                KKArgs
            );
        }
    }
    AddKernelInfos(Name, AT_KERINFO_OPER, LayerOp, 0);
    AddKernelInfos(Name, AT_KERINFO_BANDWIDTH, LayerBandwidth, 0);
    AddKernelArgDimExplicit(Name, "In", ArgDType, 3, NumInputs, NumFeatures, 2);
    AddKernelArgDim(Name, "Trees", 2, NumTrees, 4);
    AddKernelArgDim(Name, "Nodes", 2, NumNodes, [[TREE_STRUCT_SIZE]]);
    if (OutputScores)
        AddKernelArgDimExplicit(Name, "Scores", ArgDType, 3, NumInputs, NumClasses, 2);
    if (InputBases)
        AddKernelArgDimExplicit(Name, "Bases", ArgDType, 2, NumClasses, 2);
    if (OutputClasses)
        AddKernelArgDim(Name, "Classes", 2, NumInputs, 2);
    return (Kernel!=0);
}

"""

TREE_STRUCT_SIZE = 8


def write_lines(code, lines, replace=None):
    if replace is None:
        for line in lines.splitlines():
            code.write(line)
    else:
        for line in lines.splitlines():
            code.write(line.replace(*replace))


# Tree element structure
# Index - encodes index and conditional comparison if more than one or class id for weight for leaves
# Value - class weight on leaves or threshold to test on inner nodes
# true offset - offset to next node if comparison true or 0 if leaf
# false offset - offset to next node if comparison false or 1 if leaf and another leaf record follows or 0
#                (There can be multiple leaf records for a single leaf to allow scores for multiple classes)


@paramstype(TreeEnsembleClassifierNode)
@ktype('float')
class TreeEnsembleFP16Generator(GeneratorBase):

    @classmethod
    def basic_kernel_header_types_generator(cls, gen: "CodeGenerator", node: TreeEnsembleClassifierNode, qrec, cname, code=None) -> bool:
        cache = gen.generator_cache.setdefault(cls, {})

        kernel_cache = cache.setdefault(
            "basic_kernel_header_types_generator", {})

        ktok, _, _, _, _, _, _ = cls.kernel_signature(gen, node, qrec)
        node_type_name = cls.node_type_name(ktok)
        cargs_type_name = cls.cargs_type_name(ktok)
        if not kernel_cache.get(node_type_name):
            in_dtype = qrec.in_qs[0].dtype
            kernel_cache[node_type_name] = True

            ctype = "f16" if in_dtype == np.float16 else \
                "f16a" if in_dtype == bfloat16 else "short"

            if ctype == "F16":
                # code.write('#include "CNN_Defines_fp16.h"')
                code.write('#include "CNN_FloatType.h"').nl()

            code.comment(f"Node structure for {node.name}")
            code.write("typedef struct {")
            code.indent()
            code.write("unsigned short Index;")
            code.write(f"{ctype} Value;")
            code.write("unsigned short TrueOffset;")
            code.write("unsigned short FalseOffset;")
            code.deindent()
            code.write(f"}} {node_type_name};")
            code.nl()

            code.comment(f"Argument structure for {node.name}")
            code.write("typedef struct {")
            code.indent()
            regex_sub = re.compile(r"\[\[\[([\w_]+)\]\]\]")
            subs = {
                'IN_TYPE': ctype,
                'OUT_TYPE': ctype,
                'ACCUM_TYPE': ctype if ctype in ['F16', 'f16', 'f16a'] else 'int'
            }
            for arg_type, arg_name in ARGS:
                match = regex_sub.search(arg_type)
                if match:
                    arg_type = arg_type.replace(f'[[[{match.group(1)}]]]', subs[match.group(1)])
                code.write(f"{arg_type} {arg_name};")
            code.deindent()
            code.write(f"}} {cargs_type_name};")
            code.nl()

        if not kernel_cache.get(ktok):
            kname = cls.ksig_name(ktok)
            kernel_cache[ktok] = True
            code.write(f'extern void {kname}({cargs_type_name} *Arg);')

    @classmethod
    def basic_kernel_model_generator(cls, gen, node, qrec, cname, code=None) -> bool:
        kernel_cache = gen.generator_cache.setdefault(cls, {})
        cache = kernel_cache.setdefault("basic_kernel_model_generator", {})

        ktok, _, _, _, _, _, _ = cls.kernel_signature(gen, node, qrec)
        cargs_type_name = cls.cargs_type_name(ktok)

        if not cache.get(cargs_type_name):
            cache[cargs_type_name] = True
            code.write(f'LibKernelTemplate("{cargs_type_name}",')
            code.indent()
            cls.write_cargs(code, ktok[5])
            code.deindent()
            code.write(');')
            code.nl()

        if not cache.get(ktok):
            cache[ktok] = True
            kname = cls.ksig_name(ktok)
            cargs_type_name = cls.cargs_type_name(ktok)
            code.write(f'LibKernel("{kname}", CALL_PARALLEL,')
            code.indent()
            cls.write_cargs(code, ktok[5], comma=True)
            code.write(f'"{cargs_type_name}", NULL')
            code.deindent()
            code.write(');')
            code.nl()

    @classmethod
    def basic_kernel_source_generator(cls, gen, node, qrec, cname, code=None) -> bool:
        kernel_cache = gen.generator_cache.setdefault(cls, {})
        cache = kernel_cache.setdefault("basic_kernel_source_generator", {})
        ktok, node_cmp, has_bases, _, has_classes, multi_input, sync = cls.kernel_signature(
            gen, node, qrec)
        if cache.get(ktok):
            return True
        cache[ktok] = True

        subs = {
            'LOG': 0,
            'IN_TYPE': ktok[5],
            'OUT_TYPE': ktok[6],
            'ACCUM_TYPE': ktok[5],
            'IN_TYPE_SIG': ktok[5],
            'OUT_TYPE_BITS': 16,
            'KNAME': cls.ksig_name(ktok),
            'MULTI_INPUT': multi_input,
            'HAS_BASES': has_bases,
            'HAS_CLASSES': has_classes,
            'CMP_OPER': False if node_cmp == "Multi" else CCMP_OPS[node_cmp.upper()],
            'SYNC_SCORES': sync,
            'BINARY_CLASS': node.binary_classifier,
            'POS_WEIGHTS': node.weights_are_all_positive
        }
        code.substitute(TEMPLATE_KER_TREEPAR, subs)

    @classmethod
    def user_kernel_source_generator(cls, gen, node, qrec, cname, code=None) -> bool:
        kernel_cache = gen.generator_cache.setdefault(cls, {})
        if kernel_cache.get('user_kernel_source_generator'):
            return
        kernel_cache["user_kernel_source_generator"] = True
        for line in TEMPLATE_GENERATOR.splitlines():
            code.write(line.replace(
                "[[TREE_STRUCT_SIZE]]", str(TREE_STRUCT_SIZE)))

    @classmethod
    def write_cargs(cls, code: CodeBlock, ctype, comma=False):
        regex_sub = re.compile(r"\[\[\[([\w_]+)\]\]\]")
        subs = {
            'IN_TYPE': ctype,
            'OUT_TYPE': ctype,
            'ACCUM_TYPE': ctype if ctype in ['F16', 'f16', 'f16a'] else 'int'
        }
        code.write(f'CArgs({len(ARGS)}, ')
        code.indent()
        first = True
        for arg_type, arg_name in ARGS:
            match = regex_sub.search(arg_type)
            if match:
                arg_type = arg_type.replace(f'[[[{match.group(1)}]]]', subs[match.group(1)])
            if first:
                first = False
            else:
                code.append(",")
            code.write(f'TCArg("{arg_type}", "{arg_name}")')
        code.deindent()
        code.write(f'){"," if comma else ""}')

    @classmethod
    def get_bases(cls, node):
        if not np.allclose(np.asarray(node.base_values), 0.0) or hasattr(node, "TEST_BASES"):
            return node.base_values
        return None

    @classmethod
    def kernel_signature(cls, gen, node, qrec):
        node_operators = set.union(*[tree['modes']
                                   for tree in node.trees.values()])
        node_cmp = "Multi" if len(node_operators) > 1 or hasattr(
            node, "TEST_MULTI") else str.capitalize(node_operators.pop())

        num_features = node.in_dims[0].shape[1]

        idx_bits = math.log2(max(num_features, node.num_classes))
        multi_bits = 3 if node_cmp == "Multi" else 0

        if idx_bits + multi_bits > 16:
            raise NotImplementedError(f"{node.name} too many bits to represent classes "
                                      f"or features idx {idx_bits} op {multi_bits}")

        has_bases = bool(cls.get_bases(node))

        edges = gen.hidden_graph.indexed_out_edges(node)
        has_classes = bool(edges[0])
        has_scores = len(edges) > 1 and bool(edges[1])

        multi_input = node.in_dims[0].shape[0] > 1

        sync = False

        if qrec.in_qs[0].dtype == bfloat16:
            in_type = out_type = 'f16a'
        elif qrec.in_qs[0].dtype == np.float16:
            in_type = out_type = 'f16'
        elif qrec.in_qs[0].dtype == np.int16:
            in_type = "short"
            out_type = "short"
        else:
            raise NotImplementedError(f"{node.name} quantization choice not implemented")

        return (node_cmp, has_bases, has_classes, multi_input, sync, in_type, out_type), node_cmp, has_bases, has_scores, has_classes, multi_input, sync

    @classmethod
    def ksig_name(cls, ktok):
        node_cmp, has_bases, has_classes, multi_input, sync, in_type, _ = ktok

        return (f"KerTreeClassifier_ParTree_{node_cmp}"
                f"{'_Bases' if has_bases else ''}"
                f"{'_Classes' if has_classes else ''}"
                f"{'_Multi' if multi_input else ''}"
                f"{'_Sync' if sync else ''}"
                f"_{'fp' if in_type == 'short' else in_type}")

    @classmethod
    def node_type_name(cls, ktok):
        _, _, _, _, _, in_type, _ = ktok
        return f"KerTreeClassifierNode_{'fp' if in_type == 'short' else in_type}_T"

    @classmethod
    def cargs_type_name(cls, ktok):
        _, _, _, _, _, in_type, _ = ktok
        return f"KerTreeClassifier_{'fp' if in_type == 'short' else in_type}_T"

    @classmethod
    def globals_generator(cls, gen, node, qrec, pnode, fnode) -> bool:
        _, node_cmp, _, _, _, _, _ = cls.kernel_signature(gen, node, qrec)
        trees = []
        tree_nodes = []
        offset = 0
        dtype = qrec.in_qs[0].dtype
        for tree in sorted(node.trees.values(), key=len):
            visit = [(tree['root'], None, 0)]
            trees.append(len(tree_nodes))
            while visit:
                tree_node, update, old_offset = visit.pop(0)
                offset = len(tree_nodes)
                if tree_node['mode'] == "LEAF":
                    if not tree_node['weights']:
                        # adds zero
                        tree_nodes.append(
                            [np.uint16(0), np.uint16(0), np.uint16(0), np.uint16(0)])
                    else:
                        # leaf for each class weight - false offset is 0 if no more
                        numw = len(tree_node['weights'])
                        for widx, (cid, val) in enumerate(tree_node['weights']):
                            tree_nodes.append([np.uint16(cid), dtype(val).view(np.uint16), np.uint16(0),
                                               np.uint16(0 if widx == numw - 1 else 1)])
                else:
                    # If switch for comparison - op is in bottom 3 bits
                    if node_cmp == "Multi":
                        feat_idx = np.uint16(
                            (tree_node['feat_id'] << 3)) + np.uint16(CCMP_IDX[tree_node['mode'].upper()])
                    else:
                        feat_idx = np.uint16(tree_node['feat_id'])
                    rec = [feat_idx, dtype(tree_node['value']).view(np.uint16),
                           np.uint16(0), np.uint16(0)]
                    tree_nodes.append(rec)
                    visit.append((tree_node['links'][True], (rec, 2), offset))
                    visit.append((tree_node['links'][False], (rec, 3), offset))
                if update:
                    update[0][update[1]] = offset - old_offset

        kernel_cache = gen.generator_cache.setdefault(cls, {})
        kernel_cache.setdefault(node, {})['node_count'] = len(tree_nodes)

        cname_trees, file_name_trees = gen_constant(gen, node, node, "trees")
        contents = np.array(trees, dtype=np.int32)
        qtype = QType.Pow2(bits=32, q=0, signed=True)
        trees_info = ConstantInfo(file_name_trees, qtype, contents=contents)
        gen.globals.append(GlobalArgInfo(qtype.ctype, cname_trees,
                                         gen.opts['default_global_home_location'],
                                         gen.opts['default_global_exec_location'],
                                         const_info=trees_info))

        cname_bases, file_name_bases = gen_constant(gen, node, node, "nodes")
        contents = np.array(list(itertools.chain.from_iterable(
            tree_nodes)), dtype=np.uint16).view(np.uint8)
        qtype = QType.Pow2(bits=8, q=0, signed=False)
        bases_info = ConstantInfo(file_name_bases, qtype, contents=contents)
        gen.globals.append(GlobalArgInfo(qtype.ctype, cname_bases,
                                         gen.opts['default_global_home_location'],
                                         gen.opts['default_global_exec_location'],
                                         const_info=bases_info))

        base_values = cls.get_bases(node)
        if base_values:
            cname_bases, file_name_bases = gen_constant(
                gen, node, node, "bases")
            contents = np.array(base_values, dtype=dtype)
            qtype = QType(dtype=dtype)
            bases_info = ConstantInfo(
                file_name_bases, qtype, contents=contents)
            gen.globals.append(GlobalArgInfo(qtype.ctype, cname_bases,
                                             gen.opts['default_global_home_location'],
                                             gen.opts['default_global_exec_location'],
                                             const_info=bases_info))

    @classmethod
    def bindings_generator(cls, gen, node, qrec, in_eparams, out_eparams, cname) -> bool:
        gen.bindings.append(
            CommentBindingList("Node {} inq {} outq {}", node.name,
                               str(qrec.in_qs[0]), str(qrec.out_qs[0]))
        )
        bindings = [GNodeArgEdge(in_eparams[0]),
                    GNodeArgNode(node, "trees"),
                    GNodeArgNode(node, "nodes")]

        _, _, has_bases, has_scores, has_classes, _, _ = cls.kernel_signature(
            gen, node, qrec)
        if has_bases:
            bindings.append(GNodeArgNode(node, "bases"))
        if has_scores:
            bindings.append(GNodeArgEdge(out_eparams[1], "GNA_OUT"))
        if has_classes:
            bindings.append(GNodeArgEdge(out_eparams[0], "GNA_OUT"))

        gen.bindings.append(
            NodeBindingList(cname, *bindings, node_weight=node.at_options.sort_node_weight)
        )

    @classmethod
    def kernel_generator(cls, gen, node, qrec, in_eparams, out_eparams, cname) -> bool:
        del in_eparams, out_eparams
        ktok, _, has_bases, has_scores, has_classes, _, sync = cls.kernel_signature(
            gen, node, qrec)
        kname = cls.ksig_name(ktok)
        node_count = gen.generator_cache.get(
            cls, {}).get(node, {})['node_count']
        opts = 1 if has_classes else 0
        opts += 2 if has_scores else 0
        opts += 4 if has_bases else 0
        opts += 8 if sync else 0

        gen.kernels.append(TreeEnsembleKernel(
            node.name, cname, kname, node_count, node, qrec, opts))
        return True


class TreeEnsembleKernel(NewAutoTilerKernel):
    CALL_TEMPLATE = '''// generator for {node_name}
CNN_TreeEnsembleClassifier_f16("{cname}", "{kname}", {gen_ctrl}, {arg_dtype}, {NumInputs}, {NumFeatures},
                                {NumClasses}, {NumTrees}, {NumNodes}, {Opts});
'''

    def __init__(self, node_name, cname, kname, node_count, params: TreeEnsembleClassifierNode, qrec, opts, gen_ctrl=None):
        if gen_ctrl is None:
            self.gen_ctrl = gen_ctrl = GenCtrl(None, cname=cname)
        else:
            gen_ctrl.cname = cname
            self.gen_ctrl = gen_ctrl

        in_shape = params.in_dims[0].shape

        # attributes affecting generation
        attrs = {
            'arg_dtype': get_argdtype(qrec.in_qs[0].dtype),
            'NumInputs': in_shape[0],
            'NumFeatures': in_shape[1],
            'NumClasses': params.num_classes,
            'NumTrees': len(params.trees),
            'NumNodes': node_count,
            'Opts': opts
        }

        # other attributes
        extra_attrs = {
            'cname': cname,
            'kname': kname,
            'node_name': node_name
        }
        super().__init__(attrs, extra_attrs, gen_ctrl=gen_ctrl)
