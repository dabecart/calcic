"""
assembler_calci32.py

Converts the TAC into CALCI32 assembly language. 

calcic. Written by @dabecart, 2026.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import math
import enum
from typing import Type, TypeVar, Final, Callable

from src.TAC import *
from src.calci32.types_calci32 import AssemblyType
from src.debug_info import *
from src.calcic_types import *
from src.builtin.builtin_functions_TAC import *
from src.calci32.types_calci32 import *

AssemblyT = TypeVar("AssemblyT", bound="AssemblyAST")

@dataclass
class FunctionValue:
    operand: AssemblerOperand
    asmbType: AssemblyType
    associatedRegs: list[REG] = field(default_factory=list)

@dataclass
class ClassifiedFuncArgs:
    # General arguments stored in registers.
    general: list[FunctionValue] = field(default_factory=list)
    # Arguments stored in the stack.
    stack: list[FunctionValue]   = field(default_factory=list)

    def getStackByteLen(self) -> int:
        ret: int = 0
        for st in self.stack:
            if st.asmbType == AssemblyType.QUADWORD:
                ret += AssemblyType.QUADWORD.size
            else:
                ret += AssemblyType.LONGWORD.size
        return ret

@dataclass
class ClassifiedReturnValues:
    # General return values stored in registers.
    general: list[FunctionValue] = field(default_factory=list)
    # Are arguments stored in the stack?
    returnedInStack: bool        = False

class AssemblyAST(ABC):
    def __init__(self, parentAST: AssemblyAST|None = None) -> None:
        super().__init__()
        # Assembly AST containing this Assembly AST node.
        self.parent = parentAST

        self.firstPass()

    # First assembler pass.
    # Traverses the TAC AST and converts it into Assembly AST.
    @abstractmethod
    def firstPass(self):
        pass

    # Second assembler pass.
    # Used to replace the Pseudo registers for a position in the stack.
    @abstractmethod
    def secondPass(self):
        pass

    # Third assembler pass.
    # Fixes invalid instructions (instructions that use two memory locations for example).
    # Adds allocation calls for the stack.
    @abstractmethod
    def thirdPass(self):
        pass

    # Emits assembly.
    @abstractmethod
    def emitCode(self) -> str:
        pass

    # Used to debug.
    @abstractmethod
    def print(self) -> str:
        pass

    def __str__(self) -> str:
        return self.print()
    
    def createChild(self, assemblerType: Type[AssemblyT], *args) -> AssemblyT:
        ret = assemblerType(*args, parentAST=self)
        # Set the parent of all the args to be this new instruction.
        for arg in args:
            if isinstance(arg, AssemblyAST):  arg.parent = ret
        return ret

    def fromTACValue(self, tacValue: TACValue, offset: int = 0) -> AssemblerOperand:
        if tacValue.isConstant:
            # Check if the constant is defined inside the AssemblerStaticConstant.CONSTANTS array.
            found: AssemblerStaticConstant|None = AssemblerStaticConstant.CONSTANTS_MAP.get(tacValue.constantValue)
            if found is not None:
                return Data(AssemblyType.fromTAC(tacValue.valueType), found.identifier, 0, self)

            # Functions behave like Data constants.
            if isinstance(tacValue.valueType, FunctionDeclaratorType):
                return Data(AssemblyType.LONGWORD, tacValue.constantValue, 0, self)

            return Immediate(tacValue, self)
        else:
            if isinstance(tacValue.valueType, ArrayDeclaratorType) or \
               (isinstance(tacValue.valueType, BaseDeclaratorType) and tacValue.valueType.baseType.name in ("STRUCT", "UNION")) or \
               offset != 0:
                return PseudoMemory(AssemblyType.fromTAC(tacValue.valueType), tacValue.print(), offset, self)
            
            return Pseudo(tacValue, self)

    def createConstant(self, t: TypeSpecifier, value: int) -> AssemblerOperand:
        return self.fromTACValue(TACValue(True, t.toBaseType(), str(value)))

    def copyBytes(self, src: AssemblerOperand, dst: AssemblerOperand, asmbType: AssemblyType) -> list[AssemblerInstruction]:
        # Basic MOV instruction.
        if not isinstance(src, (Memory, PseudoMemory)) or not isinstance(dst, (Memory, PseudoMemory)):
            return [MOVE(asmbType, src, dst)]

        # Multiple MOV instructions.
        ret: list[AssemblerInstruction] = []

        def applyOffset(origin: Memory|PseudoMemory, offset: int):
            copyObject = origin.createCopy()

            if isinstance(copyObject, Memory):
                copyObject.offset += offset
            elif isinstance(copyObject, PseudoMemory):
                copyObject.offset += offset
            else:
                raise ValueError(f"{origin} is not a Memory or PseudoMemory")

            return copyObject

        # Move it in chunks of 8, 4, 2 or 1.
        byteCount: int = asmbType.size
        offset: int = 0
        while offset < byteCount:
            pendingBytes = byteCount - offset
            if pendingBytes >= 8:
                subMOVAsmbType = AssemblyType.QUADWORD
            elif pendingBytes >= 4:
                subMOVAsmbType = AssemblyType.LONGWORD
            elif pendingBytes >= 2:
                subMOVAsmbType = AssemblyType.WORD
            else:
                subMOVAsmbType = AssemblyType.BYTE

            offsetedSrc = applyOffset(src, offset)
            offsetedDst = applyOffset(dst, offset)

            ret.append(MOVE(subMOVAsmbType, offsetedSrc, offsetedDst))

            offset += subMOVAsmbType.size

        return ret

    """
    Used to transfer bytes from a register when the number of bytes is not standard.
    """
    def copyBytesFromRegister(self, reg: REG, dst: AssemblerOperand, byteCount: int) -> list[AssemblerInstruction]:
        if not isinstance(dst, PseudoMemory):
            raise ValueError("Expected a PseudoMemory in copyBytesToRegister")

        instList: list[AssemblerInstruction] = []
        offset: int = 0

        # We will be shifting right by 8 bits. Load 8 into OP2.
        instList.append(
            MOVE(AssemblyType.BYTE, 
                self.createConstant(TypeSpecifier.UCHAR, 8),
                Register(AssemblyType.BYTE, REG.OP2)),
        )

        while offset < byteCount:
            dstCopy = dst.createCopy()
            dstCopy.offset = dst.offset + offset

            # Move the LSB to the destination.
            instList.append(MOVE(AssemblyType.BYTE, Register(AssemblyType.BYTE, reg), dstCopy))
            if offset < byteCount - 1:
                # Move reg into OP1 to shift it.
                instList.append(
                    MOVE(AssemblyType.WORD, Register(AssemblyType.WORD, reg), Register(AssemblyType.WORD, REG.OP1))
                )
                # Shift right and store in reg.
                instList.append(
                    ALU(ALUOP.SHR, AssemblyType.WORD, Register(AssemblyType.WORD, reg))
                )
            offset += 1

        return instList

    """
    Used to transfer bytes to a register when the number of bytes is not standard.
    """
    def copyBytesToRegister(self, src: AssemblerOperand, reg: REG, byteCount: int) -> list[AssemblerInstruction]:
        if not isinstance(src, PseudoMemory):
            raise ValueError("Expected a PseudoMemory in copyBytesToRegister")
        
        instList: list[AssemblerInstruction] = []
        offset: int = byteCount - 1

        # We will be shifting left by 8 bits. Load 8 into OP2.
        instList.append(
            MOVE(AssemblyType.BYTE, 
                self.createConstant(TypeSpecifier.UCHAR, 8),
                Register(AssemblyType.BYTE, REG.OP2)),
        )

        while offset >= 0:
            srcOp = src.createCopy()
            srcOp.offset = src.offset + offset

            # Move to the LSB of the register.
            instList.append(MOVE(AssemblyType.BYTE, srcOp, Register(AssemblyType.BYTE, reg)))
            if offset > 0:
                # Move reg into OP1 to shift it.
                instList.append(
                    MOVE(AssemblyType.WORD, Register(AssemblyType.WORD, reg), Register(AssemblyType.WORD, REG.OP1))
                )
                # Shift left and store in reg.
                instList.append(
                    ALU(ALUOP.SHL, AssemblyType.WORD, Register(AssemblyType.WORD, reg))
                )
            offset -= 1

        return instList

class AssemblerProgram(AssemblyAST):
    def __init__(self, program: TACProgram, parentAST: AssemblyAST | None = None) -> None:
        self.program = program
        super().__init__(parentAST)
        self.secondPass()
        self.thirdPass()

    def firstPass(self):
        self.programDefs: list[AssemblyAST] = []

        for topLevel in self.program.topLevel:
            match topLevel:
                case TACStaticVariable():
                    if topLevel.isReadOnly:
                        # Create a 'section .rodata' constant.
                        AssemblerStaticConstant.newComplexConstant(
                            topLevel.valueType,
                            topLevel.identifier,
                            topLevel.isGlobal,
                            topLevel.initialization
                        )
                    else:
                        # Create a 'section .data' constant.
                        topLevelAssembly = self.createChild(
                            AssemblerStaticVariable, 
                            AssemblyType.fromTAC(topLevel.valueType),
                            topLevel.isGlobal,
                            topLevel.identifier,
                            topLevel.initialization
                        )
                        self.programDefs.append(topLevelAssembly)

                case TACFunction():
                    topLevelAssembly = self.createChild(AssemblerFunction, topLevel)
                    self.programDefs.append(topLevelAssembly)

                case _:
                    raise ValueError(f"Invalid type {topLevel} in top level instructions")

    def secondPass(self):
        pass

    def thirdPass(self):
        pass

    def emitCode(self) -> str:
        ret: str = ""

        for func in self.programDefs:
            ret += func.emitCode() + "\n"

        # Emit the constant section.
        for constant in AssemblerStaticConstant.CONSTANTS:
            ret += f"\t.section\trodata.{constant.identifier}\n"
            if constant.isGlobal:
                ret += f"\t.globl {constant.identifier}\n"
            ret += constant.emitCode() + "\n"
        return ret

    def print(self) -> str:
        ret = ""
        for func in self.programDefs:
            ret += func.print() + "\n"
        return ret

class AssemblerStaticVariable(AssemblyAST):
    def __init__(self, assemblyType: AssemblyType, isGlobal: bool, 
                 identifier: str, initialization: list[Constant],
                 parentAST: AssemblyAST | None = None) -> None:
        self.assemblyType = assemblyType
        self.isGlobal = isGlobal
        self.identifier = identifier
        self.initialization = initialization
        super().__init__(parentAST)

    def firstPass(self):
        pass

    def secondPass(self):
        pass

    def thirdPass(self):
        pass

    def emitCode(self) -> str:
        ret = ""
        if self.isGlobal:
            ret =  f"\t.globl {self.identifier}\n"

        allZeroPadding: bool = True
        zeroPaddingLen: int = 0
        for init in self.initialization:
            if isinstance(init, ZeroPaddingInitializer):
                zeroPaddingLen += init.byteCount
            else:
                allZeroPadding = False
                break

        if allZeroPadding:
            ret +=  f"\t.section bss.{self.identifier}\n"
            ret += f"\t.align {self.assemblyType.alignment}\n"
            ret += f"{self.identifier}:\n"
            ret += f"\t.zero {zeroPaddingLen}\n"
        else:
            ret +=  f"\t.section data.{self.identifier}\n"
            ret += f"\t.align {self.assemblyType.alignment}\n"
            ret += f"{self.identifier}:\n"
            
            for const in self.initialization:
                if isinstance(const, ZeroPaddingInitializer):
                    ret += f"\t.zero {const.byteCount}\n"
                elif isinstance(const, PointerInitializer):
                    asmbType = AssemblyType.fromTAC(const.typeId)
                    
                    # Constant may be aliased with another name to avoid duplicated constants.
                    if const.constValue in AssemblerStaticConstant.CONSTANTS_MAP:
                        identifier = AssemblerStaticConstant.CONSTANTS_MAP[const.constValue].identifier
                    else:
                        identifier = const.constValue

                    if const.offset > 0:
                        ret += f"\t.{asmbType.getDataSectionName()} {identifier}+{const.offset}\n"
                    elif const.offset == 0:
                        ret += f"\t.{asmbType.getDataSectionName()} {identifier}\n"
                    else:
                        ret += f"\t.{asmbType.getDataSectionName()} {identifier}{const.offset}\n"
                else:
                    asmbType = AssemblyType.fromTAC(const.typeId)
                    ret += f"\t.{asmbType.getDataSectionName()} {const.constValue}\n"
        return ret
    
    def print(self) -> str:
        ret = f"--- {self.identifier} ---\n"
        for init in self.initialization:
            ret += init.print(0)
        return ret    
    
class AssemblerStaticConstant(AssemblyAST):
    # Stores the static constants of the program, without duplicates.
    CONSTANTS: list[AssemblerStaticConstant] = []
    # Key: identifier of the TACValue. Value: corresponding constant in the assembler.
    # Example: you may have str.0 = str.1 = "hi!". To save up space, both str.0 and str.1 will point
    # to the same constant.
    CONSTANTS_MAP: dict[str, AssemblerStaticConstant] = {}

    # Utility to generate constants during the assembly stage.
    @staticmethod
    def newSimpleConstant(valueType: DeclaratorType, initialization: str, isGlobal: bool,
                          alignment: int|None = None) -> AssemblerStaticConstant:
        asmbType = AssemblyType.fromTAC(valueType)
        initializationList: list[tuple[str, str]] = [(asmbType.getDataSectionName(), initialization)]

        for prevConst in AssemblerStaticConstant.CONSTANTS_MAP.values():
            if prevConst.valueType == valueType and \
               len(initializationList) == len(prevConst.initialization) and \
               all(a == b for a,b in zip(initializationList, prevConst.initialization)):
                return prevConst.copy()
        
        # Start with L as it is hidden.
        identifier: str = f"Lconst{len(AssemblerStaticConstant.CONSTANTS_MAP)}"
        # By default the alignment is calculated from the type.
        if alignment is None:
            alignment = asmbType.alignment

        ret = AssemblerStaticConstant(valueType, identifier, isGlobal, initializationList, alignment)
        AssemblerStaticConstant.CONSTANTS_MAP[identifier] = ret
        AssemblerStaticConstant.CONSTANTS.append(ret)
        return ret

    # Utility to generate assembly code for C constants.
    @staticmethod
    def newComplexConstant(valueType: DeclaratorType, identifier: str, isGlobal: bool,
                           initialization: list[Constant], alignment: int|None = None) -> AssemblerStaticConstant:
        initializationList: list[tuple[str, str]] = []
        for const in initialization:
            if isinstance(const, ZeroPaddingInitializer):
                sectionName = 'zero'
                constValue = str(const.byteCount)
            else:
                sectionName = AssemblyType.fromTAC(const.typeId).getDataSectionName()
                constValue = const.constValue

            initializationList.append((sectionName, constValue))

        for prevConst in AssemblerStaticConstant.CONSTANTS_MAP.values():
            if prevConst.valueType == valueType and \
               len(initializationList) == len(prevConst.initialization) and \
               all(a == b for a,b in zip(initializationList, prevConst.initialization)):
                # Add a new key to the constants dictionary.
                prev = prevConst.copy()
                AssemblerStaticConstant.CONSTANTS_MAP[identifier] = prev
                return prev
        
        # By default the alignment is calculated from the type.
        if alignment is None:
            alignment = AssemblyType.fromTAC(valueType).alignment

        ret = AssemblerStaticConstant(valueType, identifier, isGlobal, initializationList, alignment)
        AssemblerStaticConstant.CONSTANTS_MAP[identifier] = ret
        AssemblerStaticConstant.CONSTANTS.append(ret)
        return ret

    # "initialization" is a list of (data section name, value)
    def __init__(self, valueType: DeclaratorType, identifier: str, isGlobal: bool, 
                 initialization: list[tuple[str, str]], 
                 alignment: int, parentAST: AssemblyAST | None = None) -> None:
        self.valueType = valueType
        self.identifier = identifier
        self.isGlobal = isGlobal
        self.initialization = initialization
        self.alignment = alignment
    
        super().__init__(parentAST)

    def copy(self) -> AssemblerStaticConstant:
        return AssemblerStaticConstant(
            self.valueType, self.identifier, self.isGlobal, self.initialization, self.alignment, self.parent)

    def firstPass(self):
        pass

    def secondPass(self):
        pass

    def thirdPass(self):
        pass

    # Converts byte objects grouped together into ascii or asciz.
    def preprocessInitializations(self):
        newInit: list[tuple[str, str]] = []
        byteGrouping: str = ""

        def unescapeString(string: str) -> str:
            unesc = repr(string)
            unquoted = unesc[1:-1]
            if unesc[0] == '"':
                # Surrounded with "".
                unquoted = unquoted.replace("'", "\\'")
            else:
                # Surrounded with ''.
                unquoted = unquoted.replace('"', '\\"')
            return f'"{unquoted}"'

        def addAsciiInitializer():
            nonlocal byteGrouping
            if byteGrouping == "":
                return

            if byteGrouping[-1] == "\0":
                # Add an asciz instruction removing the null character.
                newInit.append(("asciz", unescapeString(byteGrouping[:-1])))
            else:
                # Add an ascii instruction.
                newInit.append(("ascii", unescapeString(byteGrouping)))
            # Restart the variable.
            byteGrouping = ""

        for dataSection, value in self.initialization:
            if dataSection == "byte":
                intVal = int(value)
                if 0 <= intVal < 128:
                    if byteGrouping != "" and byteGrouping[-1] == '\0':
                        # The previous string is null terminated.
                        addAsciiInitializer()
                    byteGrouping += chr(intVal)
                else:
                    addAsciiInitializer()
                    # Add it directly as a "byte".
                    newInit.append((dataSection, value))
            else:
                addAsciiInitializer()
                # Add the same initializer to the list.
                newInit.append((dataSection, value))

        addAsciiInitializer()
        return newInit

    def emitCode(self) -> str:
        ret  = f"\t.align {self.alignment}\n"
        ret += f"{self.identifier}:\n"
        for dataSection, value in self.preprocessInitializations():
            ret += f"\t.{dataSection} {value}\n"
        return ret

    def print(self) -> str:
        return f"StaticConstant({self.initialization})\n"

class REG(enum.Enum):
    # Caller-saved registers.
    R0      = "r0"  # 1st parameter. 1st return.
    R1      = "r1"  # 2nd parameter. 2nd return.
    R2      = "r2"  # 3rd parameter.
    R3      = "r3"  # 4th parameter.
    R4      = "r4"  # 5th parameter.
    R5      = "r5"  # 6th parameter.
    R6      = "r6"  # Used during the first pass as intermediary register. It gets coalesced.
    R7      = "r7"  # Used during the first pass as intermediary register. It gets coalesced.
    R8      = "r8"  # Fix-up register. Used in the second pass as intermediary register. Doesn't get coalesced.
    R9      = "r9"  # Fix-up register. Used in the second pass as intermediary register. Doesn't get coalesced.
    # Callee-saved registers. 
    R10     = "r10"
    R11     = "r11"
    RSP     = "rsp"
    RSB     = "rsb"
    # Special registers.
    OP1     = "op1"
    OP2     = "op2"

    def isCalleeSaved(self) -> bool:
        return self in (REG.R10, REG.R11, REG.RSP, REG.RSB, REG.OP1, REG.OP2)

REG_ORDER: Final[list[REG]] = [REG.R0, REG.R1, REG.R2, REG.R3, REG.R4, REG.R5]
RETURN_REGS: Final[list[REG]] = [REG.R0, REG.R1]

class AssemblerFunction(AssemblyAST):
    def __init__(self, function: TACFunction, parentAST: AssemblyAST | None = None) -> None:
        self.function = function

        self.identifier: str = self.function.identifier
        self.instructions: list[AssemblerInstruction] = []

        self.calleeSavedRegs: list[REG] = []

        self.classifiedArgs = ClassifiedFuncArgs()
        self.retValues = ClassifiedReturnValues()

        super().__init__(parentAST)
        # super() calls the first pass.

        # Substitute Pseudo values (which would be stored in memory) for Registers where possible.
        regAlloc = RegisterAllocator(self.instructions, self.retValues)
        self.instructions = regAlloc.allocateRegisters()
        self.calleeSavedRegs = regAlloc.getCalleeSavedRegisters()

        self.secondPass()
        self.thirdPass()

    def createInst(self, assemblerType: Type[AssemblerInstruction], *args) -> AssemblerInstruction:
        ret = assemblerType(*args, parentAST=self)
        self.instructions.append(ret)

        # Set the parent of all the args to be this new instruction.
        for arg in args:
            if isinstance(arg, AssemblyAST):  arg.parent = ret

        return ret

    def classifyArguments(self, arguments: list[TACValue], returnStoredInStack: bool) -> ClassifiedFuncArgs:
        ret = ClassifiedFuncArgs()

        # Saved registers are R0 to R5, except when the return is stored in the stack. In that case,
        # is from R1 to R5.
        regsAvailable: int = (len(REG_ORDER)-1) if returnStoredInStack else len(REG_ORDER)

        for arg in arguments:
            destinationValue = self.fromTACValue(arg)
            argType = destinationValue.assemblyType

            if argType.isScalar():
                # Quads need to use two 32-bit registers.
                argLen: int = 2 if argType == AssemblyType.QUADWORD else 1
                if regsAvailable >= argLen:
                    ret.general.append(FunctionValue(destinationValue, argType))
                    regsAvailable -= argLen
                else:
                    ret.stack.append(FunctionValue(destinationValue, argType))
            else:
                # This is a structure argument.
                useStack: bool = True

                # If the first member is not memory, then the structure will use a mix of registers.
                # If it is, all following members will also be memory, and so the struct will go 
                # into the stack.
                if argType.members[0].classType != AssemblyClassType.MEMORY:
                    tentativeRegs: list[FunctionValue] = []
                    offset = 0
                    for member in argType.members:
                        # Create an offsetted operand with the original type of the member.
                        asmbMember = PseudoMemory(argType, arg.vbeName, offset, self)
                        offset += member.byteSize

                        # Now, this operand needs to be "moved" using the following type.
                        memberAsmbType = member.toAssemblyType()
                        if member.classType == AssemblyClassType.INTEGER:
                            tentativeRegs.append(FunctionValue(asmbMember, memberAsmbType))
                        else:
                            raise ValueError()

                    # If there are enough free registers, add them to the register arrays.
                    if len(tentativeRegs) <= regsAvailable:
                        ret.general.extend(tentativeRegs)
                        regsAvailable -= len(tentativeRegs)
                        # Don't use the stack.
                        useStack = False
                
                if useStack:
                    offset = 0
                    for member in argType.members:
                        asmbMember = PseudoMemory(argType, arg.vbeName, offset, self)
                        offset += member.byteSize
                        ret.stack.append(FunctionValue(asmbMember, member.toAssemblyType()))

        return ret
        
    def classifyReturnValue(self, retValue: TACValue) -> ClassifiedReturnValues:
        asmbType = AssemblyType.fromTAC(retValue.valueType)

        if asmbType.isScalar():
            retAsmbVal = self.fromTACValue(retValue)
            return ClassifiedReturnValues(
                general = [FunctionValue(retAsmbVal, retAsmbVal.assemblyType)]
            )

        if asmbType.members[0].classType == AssemblyClassType.MEMORY:
            # The return is stored in the stack.
            return ClassifiedReturnValues(
                returnedInStack = True
            )
        
        # The return is stored in registers.
        regArgs: list[FunctionValue] = []
        offset: int = 0
        for member in asmbType.members:
            asmbMember = PseudoMemory(asmbType, retValue.vbeName, offset, self)
            offset += member.byteSize

            if member.classType == AssemblyClassType.INTEGER:
                regArgs.append(FunctionValue(asmbMember, member.toAssemblyType()))
            else:
                raise ValueError()

        return ClassifiedReturnValues(
            general = regArgs 
        )

    # Binds a named parameter that arrived in registers of a variadic function.
    def bindVariadicRegArg(self, value: AssemblerOperand, asmbType: AssemblyType, saveOffset: int):
        if isinstance(value, Pseudo):
            # A pseudo (scalar) can live directly in the Register Save Area.
            Memory.stackVariables[value.name] = Memory(
                value.assemblyType, REG.RSB, saveOffset, value.parent)
        elif isinstance(value, PseudoMemory):
            # A pseudo memory (struct/union piece) is copied into a contiguous local. 
            # value.offset places each piece correctly, and the local is allocated once for the 
            # whole struct.
            self.instructions.extend(
                self.copyBytes(Memory(asmbType, REG.RSB, saveOffset), value, asmbType)
            )
        else:
            raise ValueError(f"Unexpected variadic argument operand: {value}")

    def firstPass(self):
        # Is the return value passed from the stack?
        self.returnInStack = \
            self.function.funDecl.typeId.returnDeclarator != TypeSpecifier.VOID.toBaseType() and \
            AssemblyType.fromTAC(self.function.funDecl.typeId.returnDeclarator). \
            members[0].classType == AssemblyClassType.MEMORY

        # If the function is variadic, dump all registers into a "Register Save Area". Do this only
        # if the function is not crude.
        if self.function.isVariadic and not self.function.funDecl.attributes.crude:
            # 24 bytes for registers (6x32-bit). Add 4 bytes if the return address is stored in the 
            # stack.
            registerSaveOffset = -28 if self.returnInStack else -24
            Memory.restartStackVariables(registerSaveOffset)

            # Links the offset of each register in the Register Save Area.
            REG_SAVE_AREA_OFFSET: dict[REG, int] = {}

            for reg in REG_ORDER:
                REG_SAVE_AREA_OFFSET[reg] = registerSaveOffset

                self.createInst(MOVE,
                                AssemblyType.LONGWORD,
                                Register(AssemblyType.LONGWORD, reg),
                                Memory(AssemblyType.LONGWORD, REG.RSB, registerSaveOffset))
                registerSaveOffset += 4
        else:
            # Restart the stack to calculate the right offset.
            # If the return value is stored in the stack, its address will be the first stack variable.
            Memory.restartStackVariables(-4 if self.returnInStack else 0)

        # Create the variables used as arguments. These will be stored in the stack in the same 
        # order they appear in the argument list.
        tacArgs = [TACValue(False, arg.type, arg.name) for arg in self.function.arguments]
        # Classify them.
        self.classifiedArgs: ClassifiedFuncArgs = self.classifyArguments(tacArgs, self.returnInStack)

        # If crude, do not transfer parameters to the local stack.
        if not self.function.funDecl.attributes.crude:
            if self.returnInStack:
                # Store the address of the return value, which is stored in R0 to the stack.
                self.createInst(MOVE, 
                                AssemblyType.LONGWORD,
                                Register(AssemblyType.LONGWORD, REG.R0), 
                                Memory(AssemblyType.LONGWORD, REG.RSB, -4))

            # The order of arguments is: R0 to R5 and then stack (pushed in reversed order).
            # Do not use R0 if the return value is stored in the stack.
            regArgIndex: int = 1 if self.returnInStack else 0
            for funcArg in self.classifiedArgs.general:
                value = funcArg.operand
                movAsmbType = funcArg.asmbType

                if self.function.isVariadic:
                    # Arguments are pushed onto the stack as they appear in the argument list. When the
                    # function is variadic, all registers are already pushed onto the stack in the 
                    # Register Save Area, so there's no need to push them twice.
                    # Manually convert the TACValues to Memory objects pointing to the Register Save 
                    # Area.
                    regSaveAreaOffset = REG_SAVE_AREA_OFFSET[REG_ORDER[regArgIndex]]
                    self.bindVariadicRegArg(value, movAsmbType, regSaveAreaOffset)
                else:
                    if movAsmbType.baseType == AssemblyBaseType.BYTEARRAY:
                        self.instructions.extend(self.copyBytesFromRegister(REG_ORDER[regArgIndex], value, movAsmbType.size))
                    elif movAsmbType.baseType == AssemblyBaseType.QUADWORD:
                        self.createInst(STOQ, 
                                        Register(AssemblyType.LONGWORD, REG_ORDER[regArgIndex]), 
                                        Register(AssemblyType.LONGWORD, REG_ORDER[regArgIndex+1]), 
                                        value)
                    else:
                        self.createInst(MOVE, movAsmbType, Register(movAsmbType, REG_ORDER[regArgIndex]), value)

                if movAsmbType.baseType == AssemblyBaseType.QUADWORD:
                    regArgIndex += 2
                else:
                    regArgIndex += 1

            # The arguments in the stack start at Stack(8). From then on, add in groups of four.
            stackOffset = 8
            for funcArg in self.classifiedArgs.stack:
                value = funcArg.operand
                movAsmbType = funcArg.asmbType

                if movAsmbType.baseType == AssemblyBaseType.BYTEARRAY:
                    self.instructions.extend(
                        self.copyBytes(Memory(AssemblyType.LONGWORD, REG.RSB, stackOffset), value, movAsmbType)
                    )
                else:
                    # Move from the stack.
                    self.createInst(MOVE, 
                                    movAsmbType, 
                                    Memory(value.assemblyType, REG.RSB, stackOffset), 
                                    value)
                # Increment the stack offset.
                stackOffset += 8 if movAsmbType == AssemblyType.QUADWORD else 4

        # Convert the function's TAC instructions into assembler instructions.
        for inst in self.function.instructions:
            # If crude, only __asm__ functions will be parsed.
            if self.function.funDecl.attributes.crude and not isinstance(inst, TACBuiltIn_asm):
                self.function.funDecl.raiseError("Code inside a crude function will not be parsed, unless it is an __asm__ directive")

            # Add a comment between instructions to know what each block of assembler instructions 
            # is doing. Skip labels.
            if not isinstance(inst, TACLabel):
                self.createInst(COMMENT, inst.print())

            if isinstance(inst, TACBuiltInFunction):
                self.convertBuiltInTAC(inst)
                continue

            match inst:
                case TACUnary():
                    exp: AssemblerOperand = self.fromTACValue(inst.exp)
                    dest: AssemblerOperand = self.fromTACValue(inst.result)

                    if AssemblyType.QUADWORD in (exp.assemblyType, dest.assemblyType):
                        # For long/unsigned long operations, make the call to the included long functions. These 
                        # functions are written in C, compiled separately and linked to all calci32 programs. 
                        # Source code can be found at /lib/src/arch/calci32/long.c
                        # Therefore, all long operations are taken as function calls. ABI must be followed.

                        self.createInst(MOVQ, exp, Register(AssemblyType.LONGWORD, REG.R0), Register(AssemblyType.LONGWORD, REG.R1))

                        retType: str
                        if inst.exp.valueType.isSigned():
                            retType = "long"
                        else:
                            retType = "ulong"

                        if dest.assemblyType == AssemblyType.QUADWORD:
                            retVals = [FunctionValue(Register(AssemblyType.LONGWORD, REG.R0), AssemblyType.LONGWORD),
                                       FunctionValue(Register(AssemblyType.LONGWORD, REG.R1), AssemblyType.LONGWORD)]
                        else:
                            retVals = [FunctionValue(Register(AssemblyType.LONGWORD, REG.R0), AssemblyType.LONGWORD)]

                        self.createInst(FUN, f"__{inst.operator.name.lower()}_{retType}",
                            ClassifiedFuncArgs(
                                general=[
                                    FunctionValue(Register(AssemblyType.LONGWORD, REG.R0), AssemblyType.LONGWORD),
                                    FunctionValue(Register(AssemblyType.LONGWORD, REG.R1), AssemblyType.LONGWORD)
                                ]
                            ),
                            ClassifiedReturnValues(general = retVals)
                        )

                        if dest.assemblyType == AssemblyType.QUADWORD:
                            self.createInst(STOQ, Register(AssemblyType.LONGWORD, REG.R0), Register(AssemblyType.LONGWORD, REG.R1), dest)
                        else:
                            self.createInst(MOVE, dest.assemblyType, Register(AssemblyType.LONGWORD, REG.R0), dest)

                    else:
                        match inst.operator:
                            case UnaryOperator.NOT:
                                # !(x) is the same as x == 0. The MOVE above sets the ZERO flag.
                                self.createInst(MOVE, exp.assemblyType, exp, Register(exp.assemblyType, REG.OP1))
                                self.createInst(SET, ConditionCode.EQUAL, dest)

                            case UnaryOperator.NEGATION:
                                if inst.result.valueType.isDecimal():
                                    raise ValueError()

                                else:
                                    # Use the negate ALU operation.
                                    self.createInst(MOVE, exp.assemblyType, exp, Register(exp.assemblyType, REG.OP1))
                                    self.createInst(ALU, ALUOP.NEG, dest.assemblyType, dest)

                            case UnaryOperator.BITWISE_COMPLEMENT:
                                self.createInst(MOVE, exp.assemblyType, exp, Register(exp.assemblyType, REG.OP1))
                                self.createInst(ALU, ALUOP.NOT, dest.assemblyType, dest)

                            case UnaryOperator.INCREMENT:
                                if inst.result.valueType.isDecimal():
                                    raise ValueError()
                                else:
                                    self.createInst(INC, dest.assemblyType, exp, dest)

                            case UnaryOperator.DECREMENT:
                                if inst.result.valueType.isDecimal():
                                    raise ValueError()
                                else:
                                    self.createInst(DEC, dest.assemblyType, exp, dest)

                            case _:
                                raise ValueError(f"Invalid Unary Operation: {inst.operator}")

                case TACBinary():
                    exp1: AssemblerOperand = self.fromTACValue(inst.exp1)
                    exp2: AssemblerOperand = self.fromTACValue(inst.exp2)
                    dest: AssemblerOperand = self.fromTACValue(inst.result)

                    if exp1.assemblyType == AssemblyType.QUADWORD:
                        # For long/unsigned long operations, make the call to the included long functions. These 
                        # functions are written in C, compiled separately and linked to all calci32 programs. 
                        # Source code can be found at /lib/src/arch/calci32/long.c
                        # Therefore, all long operations are taken as function calls. ABI must be followed.

                        self.createInst(MOVQ, exp1, Register(AssemblyType.LONGWORD, REG.R0), Register(AssemblyType.LONGWORD, REG.R1))

                        if exp2.assemblyType == AssemblyType.QUADWORD:
                            self.createInst(MOVQ, exp2, Register(AssemblyType.LONGWORD, REG.R2), Register(AssemblyType.LONGWORD, REG.R3))
                        else:
                            # For bitshift operations, in which the second argument is a byte.
                            self.createInst(MOVE, AssemblyType.LONGWORD, exp2, Register(AssemblyType.LONGWORD, REG.R2))

                        retType: str
                        if inst.exp1.valueType.isSigned():
                            retType = "long"
                        else:
                            retType = "ulong"

                        if dest.assemblyType == AssemblyType.QUADWORD:
                            retVals = [FunctionValue(Register(AssemblyType.LONGWORD, REG.R0), AssemblyType.LONGWORD),
                                       FunctionValue(Register(AssemblyType.LONGWORD, REG.R1), AssemblyType.LONGWORD)]
                        else:
                            retVals = [FunctionValue(Register(AssemblyType.LONGWORD, REG.R0), AssemblyType.LONGWORD)]


                        self.createInst(FUN, f"__{inst.operator.name.lower()}_{retType}",
                            ClassifiedFuncArgs(
                                general=[
                                    FunctionValue(Register(AssemblyType.LONGWORD, REG.R0), AssemblyType.LONGWORD),
                                    FunctionValue(Register(AssemblyType.LONGWORD, REG.R1), AssemblyType.LONGWORD),
                                    FunctionValue(Register(AssemblyType.LONGWORD, REG.R2), AssemblyType.LONGWORD),
                                    FunctionValue(Register(AssemblyType.LONGWORD, REG.R3), AssemblyType.LONGWORD)
                                ]
                            ),
                            ClassifiedReturnValues(general = retVals)
                        )

                        if dest.assemblyType == AssemblyType.QUADWORD:
                            self.createInst(STOQ, Register(AssemblyType.LONGWORD, REG.R0), Register(AssemblyType.LONGWORD, REG.R1), dest)
                        else:
                            self.createInst(MOVE, dest.assemblyType, Register(AssemblyType.LONGWORD, REG.R0), dest)

                    else:
                        # Move exp1 to OP1.
                        self.createInst(MOVE, exp1.assemblyType, exp1, Register(exp1.assemblyType, REG.OP1))
                        # Move exp2 to OP2.
                        if exp2.assemblyType == AssemblyType.QUADWORD:
                            # exp2 can be a quad being used as argument for an integer operation without promotion (like
                            # for bitwise shifts).
                            self.createInst(MOVE, AssemblyType.LONGWORD, exp2, Register(exp2.assemblyType, REG.OP2))
                        else:
                            self.createInst(MOVE, exp2.assemblyType, exp2, Register(exp2.assemblyType, REG.OP2))

                        match inst.operator:
                            case BinaryOperator.MODULUS:
                                if inst.result.valueType.isDecimal():
                                    raise ValueError()
                                elif inst.result.valueType.isSigned():
                                    # Save the high result, which is the one that stores the modulus. 
                                    # You need to pass a dummy register value.
                                    self.createInst(ALU, ALUOP.SDIV, dest.assemblyType, Register(dest.assemblyType, REG.R8), dest)
                                else:
                                    self.createInst(ALU, ALUOP.UDIV, dest.assemblyType, Register(dest.assemblyType, REG.R8), dest)

                            case BinaryOperator.GREATER_THAN | BinaryOperator.GREATER_OR_EQUAL | \
                                 BinaryOperator.LESS_THAN    | BinaryOperator.LESS_OR_EQUAL    | \
                                 BinaryOperator.EQUAL        | BinaryOperator.NOT_EQUAL:

                                if inst.result.valueType.isDecimal():
                                    raise ValueError()
                                else:
                                    self.createInst(ALU, ALUOP.SUB, dest.assemblyType)
                                    self.createInst(SET, 
                                                    ConditionCode.fromBinaryOperator(inst.operator, inst.exp1.valueType), 
                                                    dest)

                            case _:
                                self.createInst(ALU, 
                                                ALUOP.fromBinaryOperator(inst.operator, inst.exp1.valueType), 
                                                dest.assemblyType, dest)

                case TACJump():
                    self.createInst(JMP, inst.target)

                case TACJumpIfValue():
                    cond: AssemblerOperand = self.fromTACValue(inst.condition)
                    val: AssemblerOperand = self.fromTACValue(inst.value)

                    if cond.assemblyType == AssemblyType.QUADWORD or val.assemblyType == AssemblyType.QUADWORD:
                        self.createInst(MOVQ, cond, Register(AssemblyType.LONGWORD, REG.R0), Register(AssemblyType.LONGWORD, REG.R1))
                        self.createInst(MOVQ, val, Register(AssemblyType.LONGWORD, REG.R2), Register(AssemblyType.LONGWORD, REG.R3))

                        # Check if they're equal by calling the long comparing function.
                        self.createInst(FUN, f"__equal_long",
                            ClassifiedFuncArgs(
                                general=[
                                    FunctionValue(Register(AssemblyType.LONGWORD, REG.R0), AssemblyType.LONGWORD),
                                    FunctionValue(Register(AssemblyType.LONGWORD, REG.R1), AssemblyType.LONGWORD),
                                    FunctionValue(Register(AssemblyType.LONGWORD, REG.R2), AssemblyType.LONGWORD),
                                    FunctionValue(Register(AssemblyType.LONGWORD, REG.R3), AssemblyType.LONGWORD)
                                ]
                            ),
                            ClassifiedReturnValues(
                                general=[
                                    FunctionValue(Register(AssemblyType.LONGWORD, REG.R0), AssemblyType.LONGWORD)
                                ]
                            )
                        )

                        # The function has updated the zero flag. Use it to branch out.
                        self.createInst(BRANCH, ConditionCode.EQUAL, inst.target)

                    else:
                        # Move condition to OP1.
                        self.createInst(MOVE, cond.assemblyType, cond, Register(cond.assemblyType, REG.OP1))
                        # Move value to OP2.
                        self.createInst(MOVE, val.assemblyType, val, Register(val.assemblyType, REG.OP2))
                        self.createInst(ALU, ALUOP.SUB, cond.assemblyType)

                        if inst.condition.valueType.isDecimal():
                            raise ValueError()
                        else:
                            self.createInst(BRANCH, ConditionCode.EQUAL, inst.target)

                case TACJumpIfZero():
                    cond: AssemblerOperand = self.fromTACValue(inst.condition)

                    if cond.assemblyType == AssemblyType.QUADWORD:
                        self.createInst(MOVQ, cond, Register(AssemblyType.LONGWORD, REG.R0), Register(AssemblyType.LONGWORD, REG.R1))
                        self.createInst(FUN, f"__not_long",
                            ClassifiedFuncArgs(
                                general=[
                                    FunctionValue(Register(AssemblyType.LONGWORD, REG.R0), AssemblyType.LONGWORD),
                                    FunctionValue(Register(AssemblyType.LONGWORD, REG.R1), AssemblyType.LONGWORD),
                                ]
                            ),
                            ClassifiedReturnValues(
                                general=[
                                    FunctionValue(Register(AssemblyType.LONGWORD, REG.R0), AssemblyType.LONGWORD)
                                ]
                            )
                        )
                        self.createInst(BRANCH, ConditionCode.EQUAL, inst.target)

                    else:
                        # This move cannot be pruned as it is used to update the flags. Move condition to OP1, this will 
                        # set the zero flag and won't interfere with other registers during coalescing.
                        self.createInst(MOVE, cond.assemblyType, cond, Register(cond.assemblyType, REG.OP1))

                        if inst.condition.valueType.isDecimal():
                            raise ValueError()
                        else:
                            self.createInst(BRANCH, ConditionCode.EQUAL, inst.target)

                case TACJumpIfNotZero():
                    cond: AssemblerOperand = self.fromTACValue(inst.condition)

                    if cond.assemblyType == AssemblyType.QUADWORD:
                        self.createInst(MOVQ, cond, Register(AssemblyType.LONGWORD, REG.R0), Register(AssemblyType.LONGWORD, REG.R1))
                        self.createInst(FUN, f"__not_long",
                            ClassifiedFuncArgs(
                                general=[
                                    FunctionValue(Register(AssemblyType.LONGWORD, REG.R0), AssemblyType.LONGWORD),
                                    FunctionValue(Register(AssemblyType.LONGWORD, REG.R1), AssemblyType.LONGWORD),
                                ]
                            ),
                            ClassifiedReturnValues(
                                general=[
                                    FunctionValue(Register(AssemblyType.LONGWORD, REG.R0), AssemblyType.LONGWORD)
                                ]
                            )
                        )
                        self.createInst(BRANCH, ConditionCode.NOT_EQUAL, inst.target)

                    else:
                        # This move cannot be pruned as it is used to update the flags. Move condition to OP1, this will 
                        # set the zero flag and won't interfere with other registers during coalescing.
                        self.createInst(MOVE, cond.assemblyType, cond, Register(cond.assemblyType, REG.OP1))

                        if inst.condition.valueType.isDecimal():
                            raise ValueError()
                        else:
                            self.createInst(BRANCH, ConditionCode.NOT_EQUAL, inst.target)

                case TACCopy():
                    src = self.fromTACValue(inst.src)
                    dst = self.fromTACValue(inst.dst)
                    movInstructions = self.copyBytes(src, dst, AssemblyType.fromTAC(inst.src.valueType))
                    self.instructions.extend(movInstructions)

                case TACLoad():
                    self.createInst(MOVE,
                                    AssemblyType.LONGWORD, 
                                    self.fromTACValue(inst.src),
                                    Register(AssemblyType.LONGWORD, REG.R6))

                    dst = self.fromTACValue(inst.dst)
                    src = Memory(dst.assemblyType, REG.R6, 0)
                    movInstructions = self.copyBytes(src, dst, dst.assemblyType)
                    self.instructions.extend(movInstructions)

                case TACStore():
                    self.createInst(MOVE, 
                                    AssemblyType.LONGWORD,
                                    self.fromTACValue(inst.dst), 
                                    Register(AssemblyType.LONGWORD, REG.R6))
                    
                    src = self.fromTACValue(inst.src)
                    dst = Memory(src.assemblyType, REG.R6, 0)
                    movInstructions = self.copyBytes(src, dst, src.assemblyType)
                    self.instructions.extend(movInstructions)

                case TACGetAddress():
                    self.createInst(OFS, self.fromTACValue(inst.src), self.fromTACValue(inst.dst))

                case TACCopyToOffset():
                    src = self.fromTACValue(inst.src)
                    dst = self.fromTACValue(inst.dst, inst.byteOffset)
                    movInstructions = self.copyBytes(src, dst, src.assemblyType)
                    self.instructions.extend(movInstructions)

                case TACCopyFromOffset():
                    src = self.fromTACValue(inst.src, inst.byteOffset)
                    dst = self.fromTACValue(inst.dst)
                    movInstructions = self.copyBytes(src, dst, dst.assemblyType)
                    self.instructions.extend(movInstructions)

                case TACAddToPointer():
                    pointer = self.fromTACValue(inst.pointer)
                    index = self.fromTACValue(inst.index)

                    # Move the base address to R6.
                    self.createInst(MOVE, 
                                    AssemblyType.LONGWORD, 
                                    pointer, 
                                    Register(AssemblyType.LONGWORD, REG.R6))

                    if isinstance(index, Immediate):
                        # The index is a constant and so is the scale. Calculate it during compilation.
                        byteOffset = int(index.value.constantValue) * inst.scale
                        self.createInst(OFS, 
                                        Memory(AssemblyType.LONGWORD, REG.R6, byteOffset), 
                                        self.fromTACValue(inst.dst))
                    else:
                        # The index is a variable, load it into a register.
                        self.createInst(MOVE, 
                                        index.assemblyType, 
                                        index, 
                                        Register(index.assemblyType, REG.R7))

                        self.createInst(OFS, 
                            Indexed(
                                pointer.assemblyType, 
                                Register(AssemblyType.LONGWORD, REG.R6), 
                                Register(index.assemblyType, REG.R7), 
                                inst.scale
                            ), self.fromTACValue(inst.dst))

                case TACLabel():
                    self.createInst(LABEL, inst.identifier)

                case TACSignExtend():
                    exp = self.fromTACValue(inst.exp)
                    result = self.fromTACValue(inst.result)

                    doQuad: bool = result.assemblyType == AssemblyType.QUADWORD

                    finalMovType: AssemblyType
                    aluDest: AssemblerOperand
                    if doQuad:
                        finalMovType = AssemblyType.LONGWORD
                        aluDest = Register(AssemblyType.LONGWORD, REG.R0)
                    else:
                        finalMovType = result.assemblyType
                        aluDest = result

                    if exp.assemblyType == AssemblyType.BYTE:
                        # Store into OP1 and run the sign extend instruction.
                        self.createInst(MOVE, AssemblyType.LONGWORD, exp, Register(AssemblyType.LONGWORD, REG.OP1))
                        self.createInst(ALU, ALUOP.SEX8, finalMovType, aluDest)
                    elif exp.assemblyType == AssemblyType.WORD:
                        # Store into OP1 and run the sign extend instruction.
                        self.createInst(MOVE, AssemblyType.LONGWORD, exp, Register(AssemblyType.LONGWORD, REG.OP1))
                        self.createInst(ALU, ALUOP.SEX16, finalMovType, aluDest)
                    else:
                        self.createInst(MOVE, finalMovType, exp, aluDest)

                    if doQuad:
                        # Do a call to the extend function int -> long.
                        self.createInst(FUN, f"__signExtend_long",
                            ClassifiedFuncArgs(
                                general=[
                                    FunctionValue(Register(AssemblyType.LONGWORD, REG.R0), AssemblyType.LONGWORD)
                                ]
                            ),
                            ClassifiedReturnValues(
                                general=[
                                    FunctionValue(Register(AssemblyType.LONGWORD, REG.R0), AssemblyType.LONGWORD),
                                    FunctionValue(Register(AssemblyType.LONGWORD, REG.R1), AssemblyType.LONGWORD)
                                ]
                            )
                        )
                        self.createInst(STOQ, Register(AssemblyType.LONGWORD, REG.R0), Register(AssemblyType.LONGWORD, REG.R1), result)

                case TACZeroExtend():
                    exp = self.fromTACValue(inst.exp)
                    result = self.fromTACValue(inst.result)

                    doQuad: bool = result.assemblyType == AssemblyType.QUADWORD

                    finalMovType: AssemblyType
                    if doQuad:
                        finalMovType = AssemblyType.LONGWORD
                    else:
                        finalMovType = result.assemblyType

                    # Store into a register whilst masking it to the input type.
                    self.createInst(MOV, exp, Register(exp.assemblyType, REG.R6))

                    if doQuad:
                        # Simply write zero on the upper bytes using a CLR instruction.
                        self.createInst(CLR, AssemblyType.LONGWORD, Register(AssemblyType.LONGWORD, REG.R7))
                        self.createInst(STOQ, Register(AssemblyType.LONGWORD, REG.R6), Register(AssemblyType.LONGWORD, REG.R7), result)
                    else:
                        self.createInst(MOVE, finalMovType, Register(finalMovType, REG.R6), result)

                case TACTruncate():
                    exp = self.fromTACValue(inst.exp)
                    result = self.fromTACValue(inst.result)

                    if exp.assemblyType == AssemblyType.QUADWORD:
                        # Move the quad down to a longword.
                        # Set doOnlyLowOp to TRUE as we don't care about the high value store.
                        self.createInst(MOVQ, exp, 
                                        Register(AssemblyType.LONGWORD, REG.R6), 
                                        Register(AssemblyType.LONGWORD, REG.R8), True)
                        exp = Register(AssemblyType.LONGWORD, REG.R6)

                    # Store into a register whilst masking.
                    self.createInst(MOV, exp, Register(result.assemblyType, REG.R7))
                    # Finally, store the truncated value into the result.
                    self.createInst(MOVE, result.assemblyType, Register(result.assemblyType, REG.R7), result)

                case TACFunctionCall() | TACIndirectFunctionCall():
                    returnValues = ClassifiedReturnValues()

                    # Classify the return value.
                    if inst.returnType != TypeSpecifier.VOID.toBaseType():
                        returnValues = self.classifyReturnValue(inst.result)

                    if returnValues.returnedInStack:
                        # When the value is returned in the stack, the return value's space is 
                        # reserved on the caller. It's address is stored in R0.
                        retAsmbVal = self.fromTACValue(inst.result)
                        self.createInst(OFS, retAsmbVal, Register(AssemblyType.LONGWORD, REG.R0))

                    # Split between arguments stored in registers and arguments stored in the stack.
                    funcArgs = self.classifyArguments(inst.arguments, returnValues.returnedInStack)

                    # The stack needs to be padded so that the function arguments start from a 
                    # multiple of 8. Each cell in the stack is 4 bytes long.
                    if (funcArgs.getStackByteLen() // 4) % 2 == 0:
                        stackPadding = 0
                    else:
                        # Pad so that it starts from a multiple of 8.
                        stackPadding = 4

                    if stackPadding != 0:
                        # Allocate stack.
                        offs = self.createConstant(TypeSpecifier.INT, stackPadding)
                        # TODO: Check this, it should be done maybe with an OFS instruction.
                        self.createInst(MOVE, 
                                        AssemblyType.LONGWORD, 
                                        Register(AssemblyType.LONGWORD, REG.RSP), 
                                        Register(AssemblyType.LONGWORD, REG.OP1))
                        self.createInst(MOVE, 
                                        AssemblyType.LONGWORD, offs, Register(AssemblyType.LONGWORD, REG.OP2))
                        self.createInst(ALU, ALUOP.SUB, AssemblyType.LONGWORD, Register(AssemblyType.LONGWORD, REG.RSP))

                    # Pass the function's arguments to registers and then the stack.
                    # The order of arguments is R0 to R5 and then stack (pushed in reversed order).
                    # Skip R0 if the return value is saved in the stack, it contains the address of the return value.
                    regArgIndex: int = 1 if returnValues.returnedInStack else 0
                    for funcArg in funcArgs.general:
                        value = funcArg.operand
                        movAsmbType = funcArg.asmbType

                        if movAsmbType.baseType == AssemblyBaseType.BYTEARRAY:
                            # There may be part of a struct/union returned in a register whose byte 
                            # size is not standard, i.e. 3, 5, 6 or 7 bytes.
                            self.instructions.extend(self.copyBytesToRegister(value, REG_ORDER[regArgIndex], movAsmbType.size))
                            regArgIndex += 1
                        elif movAsmbType.baseType == AssemblyBaseType.QUADWORD:
                            self.createInst(MOVQ, 
                                            value,
                                            Register(AssemblyType.LONGWORD, REG_ORDER[regArgIndex]), 
                                            Register(AssemblyType.LONGWORD, REG_ORDER[regArgIndex+1]))
                            regArgIndex += 2
                        else:
                            self.createInst(MOVE, movAsmbType, value, Register(movAsmbType, REG_ORDER[regArgIndex]))
                            regArgIndex += 1

                    # Push the values in reversed order.
                    for funcArg in reversed(funcArgs.stack):
                        value = funcArg.operand
                        movAsmbType = funcArg.asmbType

                        if movAsmbType.baseType == AssemblyBaseType.BYTEARRAY:
                            # There may be part of a struct/union returned in a register whose byte size is not 
                            # standard. For this case, allocate as 4 bytes in the stack. 
                            offs = self.createConstant(TypeSpecifier.INT, 4)
                            self.createInst(MOVE, 
                                            AssemblyType.LONGWORD, 
                                            Register(AssemblyType.LONGWORD, REG.RSP), 
                                            Register(AssemblyType.LONGWORD, REG.OP1))
                            self.createInst(MOVE, 
                                            offs.assemblyType, offs, Register(offs.assemblyType, REG.OP2))
                            self.createInst(ALU, ALUOP.SUB, AssemblyType.LONGWORD, Register(offs.assemblyType, REG.RSP))
                            self.instructions.extend(self.copyBytes(value, Memory(value.assemblyType, REG.RSP, 0), movAsmbType))

                        elif isinstance(value, (Register, Immediate)) or value.assemblyType in (AssemblyType.LONGWORD, AssemblyType.QUADWORD):
                            # This value can be directly pushed (PSH handles quads in the inner steps).
                            self.createInst(PSH, value)
                        else:
                            # This value is under 4 bytes so it must be transferred to a register and then pushed. 
                            self.createInst(MOVE, movAsmbType, value, Register(movAsmbType, REG.R8))
                            self.createInst(PSH, Register(AssemblyType.LONGWORD, REG.R8))
                    
                    # Emit the call instruction.
                    if isinstance(inst, TACIndirectFunctionCall):
                        funcAddrs = self.fromTACValue(inst.funcAddress)
                        self.createInst(MOVE,
                                        AssemblyType.LONGWORD,
                                        funcAddrs, 
                                        Register(funcAddrs.assemblyType, REG.R6))
                        self.createInst(FUN, Register(funcAddrs.assemblyType, REG.R6), funcArgs, returnValues)
                    else:
                        self.createInst(FUN, inst.identifier, funcArgs, returnValues)

                    # Readjust the stack pointer.
                    deallocBytes = funcArgs.getStackByteLen() + stackPadding
                    if deallocBytes != 0:
                        # Deallocate stack.
                        offs = self.createConstant(TypeSpecifier.INT, deallocBytes)
                        # TODO: check if this can be done with OFS.
                        self.createInst(MOVE, 
                                        AssemblyType.LONGWORD, 
                                        Register(AssemblyType.LONGWORD, REG.RSP), 
                                        Register(AssemblyType.LONGWORD, REG.OP1))
                        self.createInst(MOVE, 
                                        offs.assemblyType, offs, Register(offs.assemblyType, REG.OP2))
                        self.createInst(ALU, ALUOP.ADD, AssemblyType.LONGWORD, Register(offs.assemblyType, REG.RSP))

                    # Retrieve the return value if function is not void and the return value is not 
                    # stored in the stack.
                    if inst.returnType != TypeSpecifier.VOID.toBaseType() and not returnValues.returnedInStack:
                        regArgIndex: int = 0
                        for retVal in returnValues.general:
                            value = retVal.operand
                            movAsmbType = retVal.asmbType

                            if movAsmbType.baseType == AssemblyBaseType.BYTEARRAY:
                                self.instructions.extend(self.copyBytesFromRegister(RETURN_REGS[regArgIndex], value, movAsmbType.size))
                                regArgIndex += 1
                            elif movAsmbType.baseType == AssemblyBaseType.QUADWORD:
                                self.createInst(STOQ, 
                                                Register(AssemblyType.LONGWORD, RETURN_REGS[regArgIndex]), 
                                                Register(AssemblyType.LONGWORD, RETURN_REGS[regArgIndex+1]),
                                                value)
                                regArgIndex += 2
                            else:
                                self.createInst(MOVE, movAsmbType, Register(value.assemblyType, RETURN_REGS[regArgIndex]), value)
                                regArgIndex += 1

                case TACReturn():
                    if inst.result.valueType != TypeSpecifier.VOID.toBaseType():
                        self.retValues = self.classifyReturnValue(inst.result)

                        if self.retValues.returnedInStack:
                            # Get the address of where the return value should be stored.
                            self.createInst(MOVE, 
                                            AssemblyType.LONGWORD,
                                            Memory(AssemblyType.LONGWORD, REG.RSB, -4), 
                                            Register(AssemblyType.LONGWORD, REG.R0))
                            # Transfer the return value to this address.
                            transferInsts = self.copyBytes(self.fromTACValue(inst.result), 
                                                          Memory(AssemblyType.LONGWORD, REG.R0, 0), 
                                                          AssemblyType.fromTAC(inst.result.valueType))
                            self.instructions.extend(transferInsts)
                        else:
                            regArgIndex: int = 0
                            for retArg in self.retValues.general:
                                value = retArg.operand
                                movAsmbType = retArg.asmbType

                                if movAsmbType.baseType == AssemblyBaseType.BYTEARRAY:
                                    self.instructions.extend(self.copyBytesToRegister(value, RETURN_REGS[regArgIndex], movAsmbType.size))
                                    retArg.associatedRegs.append(RETURN_REGS[regArgIndex])
                                    regArgIndex += 1
                                elif movAsmbType.baseType == AssemblyBaseType.QUADWORD:
                                    self.createInst(MOVQ, 
                                                    value,
                                                    Register(AssemblyType.LONGWORD, RETURN_REGS[regArgIndex]), 
                                                    Register(AssemblyType.LONGWORD, RETURN_REGS[regArgIndex+1]))
                                    retArg.associatedRegs.extend((RETURN_REGS[regArgIndex], RETURN_REGS[regArgIndex+1]))
                                    regArgIndex += 2
                                else:
                                    self.createInst(MOVE, movAsmbType, value, Register(value.assemblyType, RETURN_REGS[regArgIndex]))
                                    retArg.associatedRegs.append(RETURN_REGS[regArgIndex])
                                    regArgIndex += 1

                    self.createInst(RET)

                case _:
                    raise ValueError(f"Unexpected statement {inst} when parsing an AssemblerFunction")

    def convertBuiltInTAC(self, tac: TACBuiltInFunction):
        match tac:
            case TACBuiltIn_va_start():
                # Remember, param_ap is the address of the va_list.
                param_ap = self.fromTACValue(tac.param_ap)

                # Store this address in R6.
                self.createInst(MOVE, 
                                AssemblyType.LONGWORD, 
                                param_ap, 
                                Register(AssemblyType.LONGWORD, REG.R6))

                # Fills a va_list. Use memory addresses with (R6).
                reg_offset = Memory(AssemblyType.LONGWORD, REG.R6, 0)
                overflow_arg_area = Memory(AssemblyType.LONGWORD, REG.R6, 4)
                reg_save_area = Memory(AssemblyType.LONGWORD, REG.R6, 8)

                # - reg_offset: Register Offset. Calculated from the number of registered arguments 
                # that are passed.
                regsUsed = 1 if self.returnInStack else 0
                for arg in self.classifiedArgs.general:
                    regsUsed += 2 if arg.asmbType.baseType == AssemblyBaseType.QUADWORD else 1
                reg_offset_value = self.createConstant(TypeSpecifier.UINT, regsUsed * 4)
                self.createInst(MOVE, AssemblyType.LONGWORD, reg_offset_value, reg_offset)

                # - overflow_arg_area: Where stack arguments reside (RSB + 8 + size of named
                # arguments which spill to the stack).
                self.createInst(OFS, 
                                Memory(AssemblyType.LONGWORD, 
                                REG.RSB, 
                                8 + self.classifiedArgs.getStackByteLen()), 
                                overflow_arg_area)

                # - reg_save_area. If the return is not stored in the address, points to rbp - 24.
                # If the return is passed as an address, points to rbp - 28.
                save_area_offset = -28 if self.returnInStack else -24
                self.createInst(OFS, 
                                Memory(AssemblyType.LONGWORD, REG.RSB, save_area_offset), 
                                reg_save_area)

            case TACBuiltIn_va_arg():
                # Remember, param_ap is the address of the va_list.
                param_ap = self.fromTACValue(tac.param_ap)

                # Store this address in R6.
                self.createInst(MOVE, 
                                AssemblyType.LONGWORD, 
                                param_ap, 
                                Register(AssemblyType.LONGWORD, REG.R6))

                # Fills a va_list. Use memory addresses with (R6).
                reg_offset = Memory(AssemblyType.LONGWORD, REG.R6, 0)
                overflow_arg_area = Memory(AssemblyType.LONGWORD, REG.R6, 4)
                reg_save_area = Memory(AssemblyType.LONGWORD, REG.R6, 8)

                fromOverflowLabel = TACLabel.getNewLabelName()
                endFunctionLabel = TACLabel.getNewLabelName()

                # Check if the fetched type fits in registers (get the class of the type).
                fetchedType = AssemblyType.fromTAC(tac.param_type)

                if fetchedType.members[0].classType != AssemblyClassType.MEMORY:
                    # The value can be initially fetched from the register save area.
                    # - Calculate how many registers are needed to fetch the value.
                    num_reg = 0
                    for member in fetchedType.members:
                        if member.classType == AssemblyClassType.INTEGER:
                            num_reg += 1
                        else:
                            raise ValueError()
                    # - Verify wether arguments fit into registers.
                    if num_reg > 0:
                        # reg_offset > 24 - num_gp * 4
                        # Move reg_offset to OP1.
                        self.createInst(MOVE, AssemblyType.LONGWORD, 
                                        reg_offset, 
                                        Register(AssemblyType.LONGWORD, REG.OP1))
                        # Move (24 - num_gp * 4) to OP2.
                        self.createInst(MOVE, AssemblyType.LONGWORD, 
                                        self.createConstant(TypeSpecifier.UINT, 24 - num_reg*4),
                                        Register(AssemblyType.LONGWORD, REG.OP2))
                        self.createInst(ALU, ALUOP.SUB, AssemblyType.LONGWORD)
                        self.createInst(BRANCH, ConditionCode.GREATER_UNSIGNED, fromOverflowLabel)

                    # - If this point is reached, the value can be fetch from registers.
                    # Get the address of the reg_save_area -> R7.
                    self.createInst(MOVE, 
                                    AssemblyType.LONGWORD,
                                    reg_save_area,
                                    Register(AssemblyType.LONGWORD, REG.R7))
                    
                    memberOffset: int = 0
                    for member in fetchedType.members:
                        # Calculate where the data is: reg_save_area (R7) + reg_offset (R8) -> R9
                        self.createInst(MOVE, 
                                        AssemblyType.LONGWORD,
                                        reg_offset,
                                        Register(AssemblyType.LONGWORD, REG.R8))
                        self.createInst(OFS, 
                                        Indexed(
                                            AssemblyType.LONGWORD, 
                                            Register(AssemblyType.LONGWORD, REG.R7), 
                                            Register(AssemblyType.LONGWORD, REG.R8), 
                                            1
                                        ), 
                                        Register(AssemblyType.LONGWORD, REG.R9))
                        
                        # Copy the member data from (R9) to its place.
                        copyInsts = self.copyBytes(Memory(AssemblyType.LONGWORD, REG.R9, 0), 
                                                    self.fromTACValue(tac.result, memberOffset), 
                                                    member.toAssemblyType())
                        self.instructions.extend(copyInsts)
                        # Increment reg_offset by 4.
                        self.createInst(MOVE, AssemblyType.LONGWORD, 
                                        reg_offset, 
                                        Register(AssemblyType.LONGWORD, REG.OP1))
                        self.createInst(MOVE, AssemblyType.LONGWORD, 
                                        self.createConstant(TypeSpecifier.UINT, 4),
                                        Register(AssemblyType.LONGWORD, REG.OP2))
                        self.createInst(ALU, ALUOP.ADD, AssemblyType.LONGWORD, reg_offset)
                        # Calculate the next member offset.
                        memberOffset += member.byteSize
                    
                    self.createInst(JMP, endFunctionLabel)
                            
                # - The value is fetched from the overflow argument area.
                self.createInst(LABEL, fromOverflowLabel)

                # Get the address of the overflow_arg_area -> R7.
                self.createInst(MOVE, 
                                AssemblyType.LONGWORD,
                                overflow_arg_area,
                                Register(AssemblyType.LONGWORD, REG.R7))

                # Fetch the content from the overflow_arg_area (R7).
                copyInsts = self.copyBytes(Memory(AssemblyType.LONGWORD, REG.R7, 0), 
                                            self.fromTACValue(tac.result), 
                                            fetchedType)
                self.instructions.extend(copyInsts)

                # Increment overflow_arg_area by the size of the type. Maintain it always aligned.
                alignedReadBytes = 4 * math.ceil(fetchedType.size / 4)
                # Increment reg_offset by 4.
                self.createInst(MOVE, AssemblyType.LONGWORD, 
                                overflow_arg_area, 
                                Register(AssemblyType.LONGWORD, REG.OP1))
                self.createInst(MOVE, AssemblyType.LONGWORD, 
                                self.createConstant(TypeSpecifier.UINT, alignedReadBytes),
                                Register(AssemblyType.LONGWORD, REG.OP2))
                self.createInst(ALU, ALUOP.ADD, AssemblyType.LONGWORD, overflow_arg_area)

                self.createInst(LABEL, endFunctionLabel)
                
            case TACBuiltIn_va_end():
                pass

            case TACBuiltIn_va_copy():
                # Remember, these are the addresses of the va_list(s).
                param_dest = self.fromTACValue(tac.param_dest)
                param_src = self.fromTACValue(tac.param_src)

                # Store the addresses in R6 and R7.
                self.createInst(MOVE, 
                                AssemblyType.LONGWORD, 
                                param_dest, 
                                Register(AssemblyType.LONGWORD, REG.R6))
                self.createInst(MOVE, 
                                AssemblyType.LONGWORD, 
                                param_src, 
                                Register(AssemblyType.LONGWORD, REG.R7))

                # Transfer the bytes from (R1) to (R0).
                if not isinstance(tac.param_dest.valueType, PointerDeclaratorType):
                    raise ValueError(f"va_list is {tac.param_dest.valueType}, expected a pointer")
                
                va_list_inner_struct = AssemblyType.fromTAC(tac.param_dest.valueType.declarator)
                copyInst = self.copyBytes(Memory(va_list_inner_struct, REG.R7, 0),
                                          Memory(va_list_inner_struct, REG.R6, 0),
                                          va_list_inner_struct)
                self.instructions.extend(copyInst)

            case TACBuiltIn_asm():
                # Move the register inputs to their registers. Calculate the immediate 
                # representation of immediate inputs.
                for input, inputValue in zip(tac.asmAST.inputs, tac.inValues):
                    src = self.fromTACValue(inputValue)

                    if input.ioType == BuiltIn_asmIOType.REGISTER:
                        try:
                            register: REG = REG[input.args]
                        except:
                            tac.asmAST.raiseError(f"Invalid input register {input.args}")

                        self.createInst(MOVE,
                                        src.assemblyType,
                                        src,
                                        Register(src.assemblyType, register))

                    elif input.ioType == BuiltIn_asmIOType.IMMEDIATE:
                        if not isinstance(src, Immediate):
                            input.exp.raiseError("Not an immediate value")

                        input.setAsmbRepresentation(src.emitCode())
                    
                    else:
                        raise ValueError()

                # Write the given assembly code.
                self.createInst(CODE, tac.asmAST.generateAssemblyCode())

                # Move the outputs from the registers to the temporary output variables.
                for output, outputValue in zip(tac.asmAST.outputs, tac.outValues):
                    dst = self.fromTACValue(outputValue)

                    if output.ioType == BuiltIn_asmIOType.REGISTER:
                        try:
                            register: REG = REG[output.args]
                        except:
                            tac.asmAST.raiseError(f"Invalid output register {output.args}")

                        self.createInst(MOVE,
                                        dst.assemblyType,
                                        Register(dst.assemblyType, register),
                                        dst)
                    
                    else:
                        raise ValueError()
                    
            case _:
                raise ValueError(f"Unexpected built-in TAC {tac}")

    def secondPass(self):
        for inst in self.instructions:
            inst.secondPass()

    def thirdPass(self):
        newInstructions: list[AssemblerInstruction] = []

        # Allocate the stack. It must be 8-byte aligned.
        # Remember STACK_OFFSET is negative. Add the bytes from the callee-saved registers.
        calleeSavedRegSize = 4*len(self.calleeSavedRegs)
        functionStackAlloc = -Memory.STACK_OFFSET + calleeSavedRegSize
        # Round to the next multiple of 8. Makes it easier to align function calls.
        functionStackAlloc = 8 * math.ceil(functionStackAlloc / 8)
        # Subtract the bytes from the callee-saved registers.
        functionStackAlloc -= calleeSavedRegSize

        if functionStackAlloc > 0:
            # Allocate the stack.
            offs = self.createConstant(TypeSpecifier.INT, functionStackAlloc)
            moveStackToALU = MOVE(AssemblyType.LONGWORD, Register(AssemblyType.LONGWORD, REG.RSP), Register(AssemblyType.LONGWORD, REG.OP1))
            moveOffsToALU = MOVE(offs.assemblyType, offs, Register(offs.assemblyType, REG.OP2))
            stackAllocInstruction = ALU(ALUOP.SUB, AssemblyType.LONGWORD, Register(offs.assemblyType, REG.RSP))
            newInstructions.extend((moveStackToALU, moveOffsToALU, stackAllocInstruction))

        # We have to save the callee-saved registers.
        for reg in self.calleeSavedRegs:
            newInstructions.append(
                PSH(Register(AssemblyType.LONGWORD, reg))
            )

        # Fix the instructions.
        for inst in self.instructions:
            if isinstance(inst, RET):
                # Pop (in reversed order) the calle-saved registers.
                for reg in reversed(self.calleeSavedRegs):
                    newInstructions.append(
                        POP(Register(AssemblyType.LONGWORD, reg))
                    )
            newInstructions.extend(inst.thirdPass())

        self.instructions = newInstructions

    def emitCode(self) -> str:
        ret = f"\t.section text.{self.identifier}\n"

        if self.function.isGlobal:
            ret +=  f"\t.globl {self.identifier}\n"
        ret += f"{self.identifier}:\n"

        # Add the aliases of the function. These may be global too (check if there's a declaration of the function in
        # the context).
        for alias in self.function.funDecl.attributes.alias:
            if alias in self.function.funDecl.context.functionMap:
                if self.function.funDecl.context.functionMap[alias].isGlobal:
                    ret +=  f"\t.globl {alias}\n"
            ret += f"{alias}:\n"

        # If crude, only __asm__ functions will be parsed, no psh or mov are added.
        if not self.function.funDecl.attributes.crude:
            ret += f"\tpsh\t%rsb\n"
            ret += f"\tmov\t%rsp, %rsb\n"

        for inst in self.instructions:
            ret += inst.emitCode()

        return ret

    def print(self) -> str:
        ret = f"--- {self.identifier} ---\n"
        for inst in self.instructions:
            ret += inst.print()
        return ret

"""
INSTRUCTIONS
"""
class AssemblerInstruction(AssemblyAST):
    def __init__(self, 
                 parentAST: AssemblyAST | None = None) -> None:
        super().__init__(parentAST)

        # Used on the register allocator stage.
        self.liveRegisters: set[REG|str] = set()

    def firstPass(self):
        pass

    # Replace every operand with fn(operand). Override in each instruction.
    def mapOperands(self, fn: Callable[[AssemblerOperand], AssemblerOperand]):
        pass

    # Returns True if the instruction became a no-op and must be removed. Can be overriden.
    def isRedundant(self) -> bool:
        return False

    # Returns a list with all the operands being used by the instruction. Can be overriden.
    def getOperands(self) -> list[AssemblerOperand]:
        return []

    # Returns a list of operands needed to run the instruction. Can be overriden.
    def getUsedOperands(self) -> list[AssemblerOperand]:
        return []

    # Returns a list of operands which get updated by this instruction. Can be overriden.
    def getUpdatedOperands(self) -> list[AssemblerOperand]:
        return []

    # Can be overriden.
    def secondPass(self):
        pass

    # Returns the fixed instruction, which may include multiple instructions.
    # Can be overriden.
    def thirdPass(self) -> list[AssemblerInstruction]:
        return [self]

    @abstractmethod
    def emitCode(self) -> str:
        pass

    @abstractmethod
    def print(self) -> str:
        pass

    def convertFromPseudo(self, var): # var is an AssemblerOperand
        if isinstance(var, Pseudo):
            if var.name in TACStaticVariable.staticVariables:
                return Data(var.assemblyType, var.name, 0, var.parent)
            else:
                return Memory.convertToStackVariable(var)
        elif isinstance(var, PseudoMemory):
            if var.name in TACStaticVariable.staticVariables:
                return Data(var.assemblyType, var.name, var.offset, var.parent)
            else:
                return Memory.convertToStackMemory(var)

        return var

    # Converts the operands and results of the instruction to registers, when possible. 
    # Returns True if the function can be pruned.
    def replacePseudo(self, registerMap: dict[str, REG]) -> bool:
        def replaceOpFunc(op):
            if isinstance(op, Pseudo) and (r := registerMap.get(op.name)) is not None:
                return Register(op.assemblyType, r)
            return op
        self.mapOperands(replaceOpFunc)
        return self.isRedundant()

    def rewriteCoalesced(self, ds: DisjointSet) -> bool:
        self.mapOperands(lambda op: op.rewriteCoalesced(ds))
        return self.isRedundant()

    # Registers read to compute the addresses of the given operands.
    def getAddressedRegisters(self, *ops: AssemblerOperand) -> list[AssemblerOperand]:
        return [reg for op in ops for reg in op.getAddressRegisters()]

# Helper instruction to MOVE data (it's converted into MOV, STO, MOVQ and STOQ instructions).
class MOVE(AssemblerInstruction):
    def __init__(self, asmbType: AssemblyType, src: AssemblerOperand, dst: AssemblerOperand,
                 parentAST: AssemblyAST | None = None) -> None:
        self.asmbType = asmbType
        self.src = src
        self.dst = dst

        super().__init__(parentAST)

    def mapOperands(self, fn):
        self.src = fn(self.src)
        self.dst = fn(self.dst)

    def isRedundant(self):
        if isinstance(self.src, Pseudo) and isinstance(self.dst, Pseudo):
            return self.src.name == self.dst.name
        if isinstance(self.src, Register) and isinstance(self.dst, Register):
            return self.src.reg == self.dst.reg \
                   and self.src.assemblyType == self.dst.assemblyType
        return False

    def getOperands(self) -> list[AssemblerOperand]:
        return [self.src, self.dst]

    def getUsedOperands(self) -> list[AssemblerOperand]:
        return [self.src] + self.getAddressedRegisters(self.src, self.dst)

    def getUpdatedOperands(self) -> list[AssemblerOperand]:
        return [self.dst]

    def secondPass(self):
        self.src = self.convertFromPseudo(self.src)
        self.dst = self.convertFromPseudo(self.dst)

    def thirdPass(self) -> list[AssemblerInstruction]:
        if self.asmbType == AssemblyType.QUADWORD:
            if isinstance(self.src, Immediate) and isinstance(self.dst, (Memory, Data)):
                # Moving a quad immediate to memory. Split in two longword immediates, pass them to 
                # a register and store into memory using a STOQ operation.
                imm: int = int(self.src.valueStr)
                lowVal = imm & 0xFFFFFFFF
                highVal = (imm >> 32) & 0xFFFFFFFF

                low = self.createConstant(TypeSpecifier.UINT, lowVal)
                high = self.createConstant(TypeSpecifier.UINT, highVal)

                movToRegLow = self.createChild(MOVE, AssemblyType.LONGWORD, low, Register(AssemblyType.LONGWORD, REG.R8))
                movToRegHigh = self.createChild(MOVE, AssemblyType.LONGWORD, high, Register(AssemblyType.LONGWORD, REG.R9))
                stoOp = self.createChild(STOQ, Register(AssemblyType.LONGWORD, REG.R8), Register(AssemblyType.LONGWORD, REG.R9), self.dst)
                return movToRegLow.thirdPass() + movToRegHigh.thirdPass() + stoOp.thirdPass()

            elif isinstance(self.src, (Memory, Data)) and isinstance(self.dst, (Memory, Data)):
                # Move quad from memory to memory. Use a MOVQ and then a STOQ operation.
                movOp = self.createChild(MOVQ, self.src, Register(AssemblyType.LONGWORD, REG.R8), Register(AssemblyType.LONGWORD, REG.R9))
                stoOp = self.createChild(STOQ, Register(AssemblyType.LONGWORD, REG.R8), Register(AssemblyType.LONGWORD, REG.R9), self.dst)
                return movOp.thirdPass() + stoOp.thirdPass()

            else:
                raise ValueError(f"Cannot move a quad from {self.src.print()} to {self.dst.print()}") 

        elif (isinstance(self.src, (Immediate, Memory, Data)) and isinstance(self.dst, (Memory, Data))):
            # - MOV cannot have two memory addresses. 
            # - Cannot MOV a constant into memory.
            # Save the src into a temporary register and then pass it to the dst. 
            movToReg = self.createChild(MOVE, self.asmbType, 
                                        self.src, 
                                        Register(self.asmbType, REG.R8))
            movFromReg = self.createChild(MOVE, self.asmbType,
                                        Register(self.asmbType, REG.R8), 
                                        self.dst)
            return movToReg.thirdPass() + movFromReg.thirdPass()

        if isinstance(self.dst, Register) and self.dst.reg in (REG.OP1, REG.OP2) and self.asmbType != AssemblyType.LONGWORD:
            # Cannot move to OP1 and OP2 with different assembly types to LONGWORD.
            # Move to a temporary register and move this register to OP1/OP2.
            movToReg = self.createChild(MOVE, 
                                        self.asmbType, 
                                        self.src, 
                                        Register(self.asmbType, REG.R8))
            movFromReg = self.createChild(MOVE, 
                                          AssemblyType.LONGWORD, 
                                          Register(self.asmbType, REG.R8), 
                                          Register(AssemblyType.LONGWORD, self.dst.reg))
            return movToReg.thirdPass() + movFromReg.thirdPass()

        if isinstance(self.src, Immediate) and isinstance(self.dst, Register):
            constVal = int(self.src.value.constantValue)
            if constVal == 0:
                # If we're storing 0 into a register, it's more optimal to clear it.
                clrReg = self.createChild(CLR, self.dst.assemblyType, self.dst)
                return [clrReg]
            elif constVal == 1:
                # If we're storing 1 into a register, it's more optimal to set it unconditionally.
                clrReg = self.createChild(SET, ConditionCode.UNCONDITIONAL, self.dst)
                return [clrReg]

        return [self]

    def emitCode(self) -> str:
        # Switch between STO and MOV instructions.
        inst: str
        if isinstance(self.src, Register) and isinstance(self.dst, (Memory, Data)):
            match self.asmbType:
                case AssemblyType.LONGWORD: inst = "sto"
                case AssemblyType.WORD:     inst = "sto16"
                case AssemblyType.BYTE:     inst = "sto8"
                case _:                     raise ValueError(f"Cannot do STO on {self.asmbType.baseType}")
        elif isinstance(self.src, (Register, Immediate, LabeledImmediate, Memory, Data)) and isinstance(self.dst, Register):
            inst = "mov"
        else:
            raise ValueError(f"Cannot emit code for this MOV instruction: {self.print()}")

        if self.asmbType == AssemblyType.QUADWORD:
            raise ValueError("Cannot MOVE quadwords!")
        else:
            # Set the type to that of the instruction.
            self.src.assemblyType = self.asmbType
            self.dst.assemblyType = self.asmbType

        return f"\t{inst}\t{self.src.emitCode()}, {self.dst.emitCode()}\n"

    def print(self) -> str:
        return f"Move({self.src}, {self.dst})\n"

# Only use this MOV instruction to sign extend or zero extend.
class MOV(AssemblerInstruction):
    def __init__(self, src: AssemblerOperand, dst: Register, 
                 parentAST: AssemblyAST | None = None) -> None:

        self.src = src
        self.dst = dst

        if not isinstance(dst, Register):
            raise ValueError("Cannot create a MOV without a register destination")

        super().__init__(parentAST)

    def mapOperands(self, fn):
        self.src = fn(self.src)
        self.dst = fn(self.dst)

    def isRedundant(self):
        if isinstance(self.src, Pseudo) and isinstance(self.dst, Pseudo):
            return self.src.name == self.dst.name
        if isinstance(self.src, Register) and isinstance(self.dst, Register):
            return self.src.reg == self.dst.reg \
                                   and self.src.assemblyType == self.dst.assemblyType
        return False

    def getOperands(self) -> list[AssemblerOperand]:
        return [self.src, self.dst]

    def getUsedOperands(self) -> list[AssemblerOperand]:
        return [self.src] + self.getAddressedRegisters(self.src, self.dst)

    def getUpdatedOperands(self) -> list[AssemblerOperand]:
        return [self.dst]

    def secondPass(self):
        self.src = self.convertFromPseudo(self.src)

    def emitCode(self) -> str:
        return f"\tmov\t{self.src.emitCode()}, {self.dst.emitCode()}\n"

    def print(self) -> str:
        return f"Mov({self.src}, {self.dst})\n"

# MOVQ does not exist as a single instruction. This virtual instruction is used to move quad data 
# from memory to different registers.
class MOVQ(AssemblerInstruction):
    def __init__(self, src: AssemblerOperand, dstLow: Register, dstHigh: Register,
                 doOnlyLowOp: bool = False, 
                 parentAST: AssemblyAST | None = None) -> None:

        self.src = src
        self.dstLow = dstLow
        self.dstHigh = dstHigh
        self.doOnlyLowOp = doOnlyLowOp

        if not isinstance(dstLow, Register) or not isinstance(dstHigh, Register):
            raise ValueError("Cannot create a MOVQ without register destinations")

        super().__init__(parentAST)

    def mapOperands(self, fn):
        self.src = fn(self.src)
        self.dstLow = fn(self.dstLow)
        if not self.doOnlyLowOp:
            self.dstHigh = fn(self.dstHigh)

    def getOperands(self) -> list[AssemblerOperand]:
        ret = [self.src, self.dstLow]
        if not self.doOnlyLowOp:
            ret += [self.dstHigh]
        return ret

    def getUsedOperands(self) -> list[AssemblerOperand]:
        ret = [self.src] + self.getAddressedRegisters(self.src, self.dstLow)
        if not self.doOnlyLowOp:
            ret += self.getAddressedRegisters(self.dstHigh)
        return ret

    def getUpdatedOperands(self) -> list[AssemblerOperand]:
        ret = [self.dstLow]
        if not self.doOnlyLowOp:
            ret += [self.dstHigh]
        return ret

    def secondPass(self):
        self.src = self.convertFromPseudo(self.src)

    def thirdPass(self) -> list[AssemblerInstruction]:
        # Divide the MOVQ in two MOV instructions.
        if isinstance(self.src, (Memory, Data)):
            low = self.src.createCopy()
            high = self.src.createCopy()
            high.offset += 4

            dividedInstructions = self.createChild(MOVE, AssemblyType.LONGWORD, low, self.dstLow).thirdPass()

            if not self.doOnlyLowOp:
                dividedInstructions += self.createChild(MOVE, AssemblyType.LONGWORD, high, self.dstHigh).thirdPass()

            return dividedInstructions

        elif isinstance(self.src, Immediate):
            imm: int = int(self.src.valueStr)
            lowVal = imm & 0xFFFFFFFF
            highVal = (imm >> 32) & 0xFFFFFFFF

            low = self.createConstant(TypeSpecifier.UINT, lowVal)
            high = self.createConstant(TypeSpecifier.UINT, highVal)

            dividedInstructions = self.createChild(MOVE, AssemblyType.LONGWORD, low, self.dstLow).thirdPass()

            if not self.doOnlyLowOp:
                dividedInstructions += self.createChild(MOVE, AssemblyType.LONGWORD, high, self.dstHigh).thirdPass()

            return dividedInstructions

        raise ValueError(f"Error on {self.print()}")

    def emitCode(self) -> str:
        raise ValueError(f"Cannot emit code for {self.print()}")

    def print(self) -> str:
        return f"Movq({self.src}, {self.dstLow}, {self.dstHigh})\n"

class STOQ(AssemblerInstruction):
    def __init__(self, srcLow: Register, srcHigh: Register, dst: AssemblerOperand, 
                 parentAST: AssemblyAST | None = None) -> None:

        self.srcLow = srcLow
        self.srcHigh = srcHigh
        self.dst = dst

        if not isinstance(srcLow, Register) or not isinstance(srcHigh, Register):
            raise ValueError("Cannot create a STOQ without register sources")

        super().__init__(parentAST)

    def mapOperands(self, fn):
        self.srcLow = fn(self.srcLow)
        self.srcHigh = fn(self.srcHigh)
        self.dst = fn(self.dst)

    def getOperands(self) -> list[AssemblerOperand]:
        return [self.srcLow, self.srcHigh, self.dst]

    def getUsedOperands(self) -> list[AssemblerOperand]:
        return [self.srcLow, self.srcHigh] + self.getAddressedRegisters(self.srcLow, self.srcHigh, self.dst)

    def getUpdatedOperands(self) -> list[AssemblerOperand]:
        return [self.dst]

    def secondPass(self):
        self.dst = self.convertFromPseudo(self.dst)

    def thirdPass(self) -> list[AssemblerInstruction]:
        # Divide the STOQ in two MOV instructions.
        if isinstance(self.dst, (Memory, Data)):
            low = self.dst.createCopy()
            high = self.dst.createCopy()
            high.offset += 4

            return self.createChild(MOVE, AssemblyType.LONGWORD, self.srcLow, low).thirdPass() + \
                   self.createChild(MOVE, AssemblyType.LONGWORD, self.srcHigh, high).thirdPass()
            
        raise ValueError(f"Error on {self.print()}")

    def emitCode(self) -> str:
        raise ValueError(f"Cannot emit code for {self.print()}")

    def print(self) -> str:
        return f"Stoq({self.srcLow}, {self.srcHigh}, {self.dst})\n"

class ALUOP(enum.Enum):
    ADD     = enum.auto()
    SUB     = enum.auto()
    SMUL    = enum.auto()
    UMUL    = enum.auto()
    SDIV    = enum.auto()
    UDIV    = enum.auto()
    NEG     = enum.auto()
    AND     = enum.auto()
    OR      = enum.auto()
    XOR     = enum.auto()
    NOT     = enum.auto()
    SHL     = enum.auto()
    SHR     = enum.auto()
    ROL     = enum.auto()
    ROR     = enum.auto()
    SHLA    = enum.auto()
    SHRA    = enum.auto()
    SEX8    = enum.auto()
    SEX16   = enum.auto()

    @staticmethod
    def fromBinaryOperator(op: BinaryOperator, valueType: DeclaratorType) -> ALUOP:
        if valueType.isDecimal():
            raise ValueError()

        match op:
            case BinaryOperator.MULTIPLICATION:
                if isinstance(valueType, BaseDeclaratorType) and valueType.baseType.isSignedInt():
                    return ALUOP.SMUL
                else:
                    return ALUOP.UMUL

            case BinaryOperator.DIVISION | BinaryOperator.MODULUS:
                if isinstance(valueType, BaseDeclaratorType) and valueType.baseType.isSignedInt():
                    return ALUOP.SDIV
                else:
                    return ALUOP.UDIV

            case BinaryOperator.SUM:
                return ALUOP.ADD

            case BinaryOperator.SUBTRACT:
                return ALUOP.SUB

            case BinaryOperator.LOGIC_LEFT_SHIFT:
                return ALUOP.SHL

            case BinaryOperator.LOGIC_RIGHT_SHIFT:
                return ALUOP.SHR

            case BinaryOperator.ARITHMETIC_LEFT_SHIFT:
                return ALUOP.SHLA

            case BinaryOperator.ARITHMETIC_RIGHT_SHIFT:
                return ALUOP.SHRA

            case BinaryOperator.BITWISE_AND:
                return ALUOP.AND

            case BinaryOperator.BITWISE_XOR:
                return ALUOP.XOR

            case BinaryOperator.BITWISE_OR:
                return ALUOP.OR

            case _:
                raise ValueError(f"There's no ALU operation for operation {op}")

class ALU(AssemblerInstruction):
    def __init__(self, operation: ALUOP, asmbType: AssemblyType, 
                 dstLow: AssemblerOperand | None = None, dstHigh: AssemblerOperand | None = None,
                 parentAST: AssemblyAST | None = None) -> None:
        self.op = operation
        self.asmbType = asmbType
        self.dstLow = dstLow
        self.dstHigh = dstHigh

        if dstLow is None and dstHigh is not None:
            raise ValueError("Cannot create an ALU operation with just the RESH result.")

        super().__init__(parentAST)

    def mapOperands(self, fn):
        if self.dstLow is not None: 
            self.dstLow = fn(self.dstLow)
        if self.dstHigh is not None: 
            self.dstHigh = fn(self.dstHigh)

    def getOperands(self) -> list[AssemblerOperand]:
        ret: list[AssemblerOperand] = [Register(AssemblyType.LONGWORD, REG.OP1), 
                                       Register(AssemblyType.LONGWORD, REG.OP2)]
        if self.dstLow is not None:
            ret.append(self.dstLow)
        if self.dstHigh is not None:
            ret.append(self.dstHigh)
        return ret

    def getUsedOperands(self) -> list[AssemblerOperand]:
        ret: list[AssemblerOperand] = [Register(AssemblyType.LONGWORD, REG.OP1), 
                                       Register(AssemblyType.LONGWORD, REG.OP2)]
        if self.dstLow is not None:
            ret.extend(self.getAddressedRegisters(self.dstLow))
        if self.dstHigh is not None:
            ret.extend(self.getAddressedRegisters(self.dstHigh))
        return ret

    def getUpdatedOperands(self) -> list[AssemblerOperand]:
        ret: list[AssemblerOperand] = []
        if self.dstLow is not None:
            ret.append(self.dstLow)
        if self.dstHigh is not None:
            ret.append(self.dstHigh)
        return ret

    def secondPass(self):
        self.dstLow = self.convertFromPseudo(self.dstLow)
        self.dstHigh = self.convertFromPseudo(self.dstHigh)

    def thirdPass(self) -> list[AssemblerInstruction]:
        moveLowToReg = isinstance(self.dstLow, (Memory, Data))
        moveHighToReg = isinstance(self.dstHigh, (Memory, Data))

        if moveLowToReg and moveHighToReg:
            aluOp = self.createChild(ALU, self.op, self.asmbType, Register(self.asmbType, REG.R8), Register(self.asmbType, REG.R9))
            moveLow = self.createChild(MOVE, self.asmbType, Register(self.asmbType, REG.R8), self.dstLow)
            moveHigh = self.createChild(MOVE, self.asmbType, Register(self.asmbType, REG.R9), self.dstHigh)
            return [aluOp] + moveLow.thirdPass() + moveHigh.thirdPass()

        if moveLowToReg:
            aluOp = self.createChild(ALU, self.op, self.asmbType, Register(self.asmbType, REG.R8), self.dstHigh)
            moveLow = self.createChild(MOVE, self.asmbType, Register(self.asmbType, REG.R8), self.dstLow)
            return [aluOp] + moveLow.thirdPass()

        if moveHighToReg:
            aluOp = self.createChild(ALU, self.op, self.asmbType, self.dstLow, Register(self.asmbType, REG.R9))
            moveHigh = self.createChild(MOVE, self.asmbType, Register(self.asmbType, REG.R9), self.dstHigh)
            return [aluOp] + moveHigh.thirdPass()

        return [self]

    def emitCode(self) -> str:
        ret = f"\t{self.op.name.lower()}"

        if self.dstLow is not None:
            self.dstLow.assemblyType = self.asmbType
            ret += f"\t{self.dstLow.emitCode()}"

        if self.dstHigh is not None:
            self.dstHigh.assemblyType = self.asmbType
            ret += f", {self.dstHigh.emitCode()}"

        ret += "\n"
        return ret

    def print(self) -> str:
        return f"{self.op.name}({self.dstLow}, {self.dstHigh})\n"

# Clear.
class CLR(AssemblerInstruction):
    def __init__(self, asmbType: AssemblyType, dst: AssemblerOperand,
                 parentAST: AssemblyAST | None = None) -> None:
        self.asmbType = asmbType
        self.dst = dst

        super().__init__(parentAST)

    def mapOperands(self, fn):
        self.dst = fn(self.dst)

    def getOperands(self) -> list[AssemblerOperand]:
        return [self.dst]

    def getUsedOperands(self) -> list[AssemblerOperand]:
        return self.getAddressedRegisters(self.dst)

    def getUpdatedOperands(self) -> list[AssemblerOperand]:
        return [self.dst]

    def secondPass(self):
        self.dst = self.convertFromPseudo(self.dst)

    def thirdPass(self) -> list[AssemblerInstruction]:
        if isinstance(self.dst, (Data, Memory)):
            clrInst = self.createChild(CLR, Register(self.asmbType, REG.R8))
            moveInst = self.createChild(MOVE, self.asmbType, Register(self.asmbType, REG.R8), self.dst)
            return [clrInst] + moveInst.thirdPass()

        return [self]

    def emitCode(self) -> str:
        # Set the type to that of the instruction.
        self.dst.assemblyType = self.asmbType

        return f"\tclr\t{self.dst.emitCode()}\n"

    def print(self) -> str:
        return f"CLR({self.dst})\n"

# Increment.
class INC(AssemblerInstruction):
    def __init__(self, asmbType, src: AssemblerOperand, dst: AssemblerOperand | None = None,
                 parentAST: AssemblyAST | None = None) -> None:
        self.asmbType = asmbType
        self.src = src
        self.dst: AssemblerOperand | None = dst

        super().__init__(parentAST)

    def mapOperands(self, fn):
        self.src = fn(self.src)
        if self.dst is not None:
            self.dst = fn(self.dst)

    def getOperands(self) -> list[AssemblerOperand]:
        ret: list[AssemblerOperand] = [self.src]
        if self.dst is not None:
            ret.append(self.dst)
        return ret

    def getUsedOperands(self) -> list[AssemblerOperand]:
        ret: list[AssemblerOperand] = [self.src] + self.getAddressedRegisters(self.src)
        if self.dst is not None:
            ret.extend(self.getAddressedRegisters(self.dst))
        return ret

    def getUpdatedOperands(self) -> list[AssemblerOperand]:
        if self.dst is None:
            return [self.src]
        else:
            return [self.dst]

    def secondPass(self):
        self.src = self.convertFromPseudo(self.src)
        if self.dst is not None:
            self.dst = self.convertFromPseudo(self.dst)

    def thirdPass(self) -> list[AssemblerInstruction]:
        if isinstance(self.src, Register) and isinstance(self.dst, Register) and self.src.reg == self.dst.reg:
            singleReg = self.createChild(INC, self.asmbType, Register(self.asmbType, self.src.reg))
            return [singleReg]

        if isinstance(self.src, (Memory, Data)) and isinstance(self.dst, (Memory, Data)):
            moveSrc  = self.createChild(MOVE, self.asmbType, self.src, Register(self.asmbType, REG.R8))
            incInst  = self.createChild(INC, self.asmbType, Register(self.asmbType, REG.R8))
            moveDst  = self.createChild(MOVE, self.asmbType, Register(self.asmbType, REG.R8), self.dst)
            return moveSrc.thirdPass() + [incInst] +moveDst.thirdPass()

        moveSrc  = self.createChild(MOVE, self.asmbType, self.src, self.dst)
        incInst  = self.createChild(INC, self.asmbType, self.dst)
        return moveSrc.thirdPass() + [incInst]

    def emitCode(self) -> str:
        if self.dst is not None:
            raise ValueError("Cannot increment")

        # Set the type to that of the instruction.
        self.src.assemblyType = self.asmbType
        return f"\tinc\t{self.src.emitCode()}\n"

    def print(self) -> str:
        return f"INC({self.src})\n"

# Decrement.
class DEC(AssemblerInstruction):
    def __init__(self, asmbType, src: AssemblerOperand, dst: AssemblerOperand | None = None,
                 parentAST: AssemblyAST | None = None) -> None:
        self.asmbType = asmbType
        self.src = src
        self.dst: AssemblerOperand | None = dst

        super().__init__(parentAST)

    def mapOperands(self, fn):
        self.src = fn(self.src)
        if self.dst is not None:
            self.dst = fn(self.dst)

    def getOperands(self) -> list[AssemblerOperand]:
        ret: list[AssemblerOperand] = [self.src]
        if self.dst is not None:
            ret.append(self.dst)
        return ret

    def getUsedOperands(self) -> list[AssemblerOperand]:
        ret: list[AssemblerOperand] = [self.src] + self.getAddressedRegisters(self.src)
        if self.dst is not None:
            ret.extend(self.getAddressedRegisters(self.dst))
        return ret

    def getUpdatedOperands(self) -> list[AssemblerOperand]:
        if self.dst is None:
            return [self.src]
        else:
            return [self.dst]

    def secondPass(self):
        self.src = self.convertFromPseudo(self.src)
        if self.dst is not None:
            self.dst = self.convertFromPseudo(self.dst)

    def thirdPass(self) -> list[AssemblerInstruction]:
        if isinstance(self.src, Register) and isinstance(self.dst, Register) and self.src.reg == self.dst.reg:
            singleReg = self.createChild(DEC, self.asmbType, Register(self.asmbType, self.src.reg))
            return [singleReg]

        if isinstance(self.src, (Memory, Data)) and isinstance(self.dst, (Memory, Data)):
            moveSrc  = self.createChild(MOVE, self.asmbType, self.src, Register(self.asmbType, REG.R8))
            incInst  = self.createChild(DEC, self.asmbType, Register(self.asmbType, REG.R8))
            moveDst  = self.createChild(MOVE, self.asmbType, Register(self.asmbType, REG.R8), self.dst)
            return moveSrc.thirdPass() + [incInst] + moveDst.thirdPass()

        moveSrc  = self.createChild(MOVE, self.asmbType, self.src, self.dst)
        incInst  = self.createChild(DEC, self.asmbType, self.dst)
        return moveSrc.thirdPass() + [incInst]

    def emitCode(self) -> str:
        if self.dst is not None:
            raise ValueError(f"Cannot decrement")

        # Set the type to that of the instruction.
        self.src.assemblyType = self.asmbType
        return f"\tdec\t{self.src.emitCode()}\n"

    def print(self) -> str:
        return f"DEC({self.src})\n"

class ConditionCode(enum.Enum):
    UNCONDITIONAL           = "   "
    EQUAL                   = "eq "
    NOT_EQUAL               = "ne "
    GREATER_SIGNED          = "gs "
    GREATER_EQUAL_SIGNED    = "ges"
    LESS_SIGNED             = "ls "
    LESS_EQUAL_SIGNED       = "les"
    GREATER_UNSIGNED        = "gu "
    GREATER_EQUAL_UNSIGNED  = "geu"
    LESS_UNSIGNED           = "lu "
    LESS_EQUAL_UNSIGNED     = "leu"

    @staticmethod
    def fromBinaryOperator(op: BinaryOperator, valueType: DeclaratorType) -> ConditionCode:
        def matchSignedOperations(op: BinaryOperator) -> ConditionCode:
            match op:
                case BinaryOperator.GREATER_THAN:       return ConditionCode.GREATER_SIGNED
                case BinaryOperator.GREATER_OR_EQUAL:   return ConditionCode.GREATER_EQUAL_SIGNED
                case BinaryOperator.LESS_THAN:          return ConditionCode.LESS_SIGNED
                case BinaryOperator.LESS_OR_EQUAL:      return ConditionCode.LESS_EQUAL_SIGNED
                case BinaryOperator.EQUAL:              return ConditionCode.EQUAL
                case BinaryOperator.NOT_EQUAL:          return ConditionCode.NOT_EQUAL
                case _:
                    raise ValueError(f"Invalid conversion from BinaryOperator {op} to ConditionCode for type {valueType}")
        
        def matchUnsignedOperations(op: BinaryOperator) -> ConditionCode:
            match op:
                case BinaryOperator.GREATER_THAN:       return ConditionCode.GREATER_UNSIGNED
                case BinaryOperator.GREATER_OR_EQUAL:   return ConditionCode.GREATER_EQUAL_UNSIGNED
                case BinaryOperator.LESS_THAN:          return ConditionCode.LESS_UNSIGNED
                case BinaryOperator.LESS_OR_EQUAL:      return ConditionCode.LESS_EQUAL_UNSIGNED
                case BinaryOperator.EQUAL:              return ConditionCode.EQUAL
                case BinaryOperator.NOT_EQUAL:          return ConditionCode.NOT_EQUAL
                case _:
                    raise ValueError(f"Invalid conversion from BinaryOperator {op} to ConditionCode for type {valueType}")

        # Signed operations apply only to signed types.
        if isinstance(valueType, BaseDeclaratorType) and valueType.baseType.isSignedInt():
            return matchSignedOperations(op)

        # The rest, unsigned, decimals, pointers, use unsigned.
        return matchUnsignedOperations(op)
        
class BRANCH(AssemblerInstruction):
    def __init__(self, condition: ConditionCode, identifier: str, parentAST: AssemblyAST | None = None) -> None:
        self.condition = condition
        self.identifier = identifier
        super().__init__(parentAST)

    def emitCode(self) -> str:
        if self.condition == ConditionCode.UNCONDITIONAL:
            return f"\tjmp {self.condition.value}\tL{self.identifier}\n"
        else:
            return f"\tb{self.condition.value}\tL{self.identifier}\n"

    def print(self) -> str:
        return f"Branch({self.condition.name}, {self.identifier})\n"

class SET(AssemblerInstruction):
    def __init__(self, condition: ConditionCode, dst: AssemblerOperand, parentAST: AssemblyAST | None = None) -> None:
        self.condition = condition
        self.dst = dst
        super().__init__(parentAST)

    def mapOperands(self, fn):
        self.dst = fn(self.dst)

    def getOperands(self) -> list[AssemblerOperand]:
        return [self.dst]

    def getUsedOperands(self) -> list[AssemblerOperand]:
        return self.getAddressedRegisters(self.dst)

    def getUpdatedOperands(self) -> list[AssemblerOperand]:
        return [self.dst]

    def secondPass(self):
        self.dst = self.convertFromPseudo(self.dst)

    def thirdPass(self) -> list[AssemblerInstruction]:
        if isinstance(self.dst, (Data, Memory)):
            setInst = self.createChild(SET, self.condition, Register(self.dst.assemblyType, REG.R8))
            moveInst = self.createChild(MOVE, self.dst.assemblyType, Register(self.dst.assemblyType, REG.R8), self.dst)
            return [setInst] + moveInst.thirdPass()

        return [self]

    def emitCode(self) -> str:
        if self.condition == ConditionCode.UNCONDITIONAL:
            return f"\tset \t{self.dst.emitCode()}\n"
        else:
            return f"\ts{self.condition.value}\t{self.dst.emitCode()}\n"

    def print(self) -> str:
        return f"Set({self.condition.name}, {self.dst})\n"

class JMP(AssemblerInstruction):
    def __init__(self, identifier: str, parentAST: AssemblyAST | None = None) -> None:
        self.identifier = identifier
        super().__init__(parentAST)

    def emitCode(self) -> str:
        return f"\tjmp \tL{self.identifier}\n"

    def print(self) -> str:
        return f"Jump({self.identifier})\n"

# Offset. 
class OFS(AssemblerInstruction):
    def __init__(self, src: AssemblerOperand, dst: AssemblerOperand, 
                 parentAST: AssemblyAST | None = None) -> None:
        
        if dst.assemblyType != AssemblyType.LONGWORD:
            raise ValueError(f"OFS expects a LONGWORD as destination, received {dst.assemblyType.baseType}")

        self.src = src
        self.dst = dst
        super().__init__(parentAST)

    def mapOperands(self, fn):
        self.src = fn(self.src)
        self.dst = fn(self.dst)

    def getOperands(self) -> list[AssemblerOperand]:
        return [self.src, self.dst]

    def getUsedOperands(self) -> list[AssemblerOperand]:
        return self.getAddressedRegisters(self.src, self.dst)

    def getUpdatedOperands(self) -> list[AssemblerOperand]:
        return [self.dst]

    def secondPass(self):
        self.src = self.convertFromPseudo(self.src)
        self.dst = self.convertFromPseudo(self.dst)

    def thirdPass(self) -> list[AssemblerInstruction]:
        moveDstToReg = isinstance(self.dst, (Memory, Data))

        if isinstance(self.src, Data):
            # A data can be substituted by a simple MOV of a constant to a register (the constant is calculated from the
            # base address of the label plus the offset).
            if moveDstToReg:
                moveOp = self.createChild(MOVE, AssemblyType.LONGWORD, LabeledImmediate(self.src), Register(AssemblyType.LONGWORD, REG.R9))
                moveDst = self.createChild(MOVE, AssemblyType.LONGWORD, Register(AssemblyType.LONGWORD, REG.R9), self.dst)
                return moveOp.thirdPass() +  moveDst.thirdPass()
            else:
                moveOp = self.createChild(MOVE, AssemblyType.LONGWORD, LabeledImmediate(self.src), self.dst)
                return moveOp.thirdPass()

        if isinstance(self.src, Memory):
            # Move the index to a temporary register.
            movIndex = self.createChild(MOVE, 
                                        AssemblyType.LONGWORD,
                                        self.createConstant(TypeSpecifier.INT, self.src.offset),
                                        Register(AssemblyType.LONGWORD, REG.R8))
            # Operate using an Indexed argument.
            newSrc = Indexed(AssemblyType.LONGWORD, self.src.register, Register(AssemblyType.LONGWORD, REG.R8), 1)

            if moveDstToReg:
                newOfs = self.createChild(OFS, newSrc, Register(AssemblyType.LONGWORD, REG.R9))
                moveDst = self.createChild(MOVE, AssemblyType.LONGWORD, Register(AssemblyType.LONGWORD, REG.R9), self.dst)
                return movIndex.thirdPass() + [newOfs] + moveDst.thirdPass()
            else:
                newOfs = self.createChild(OFS, newSrc, self.dst)
                return movIndex.thirdPass() + [newOfs]

        if moveDstToReg:
            newOfs = self.createChild(OFS, self.src, Register(AssemblyType.LONGWORD, REG.R9))
            moveDst = self.createChild(MOVE, AssemblyType.LONGWORD, Register(AssemblyType.LONGWORD, REG.R9), self.dst)
            return [newOfs] + moveDst.thirdPass()

        return [self]

    def emitCode(self) -> str:
        return f"\tofs\t{self.src.emitCode()}, {self.dst.emitCode()}\n"

    def print(self) -> str:
        return f"Offset({self.src}, {self.dst})\n"

class LABEL(AssemblerInstruction):
    GENERAL_LABEL_COUNT: int = 0

    @staticmethod
    def generateLabel(posfix: str) -> str:
        label = f"{LABEL.GENERAL_LABEL_COUNT}_{posfix}"
        LABEL.GENERAL_LABEL_COUNT += 1
        return label

    def __init__(self, identifier: str, parentAST: AssemblyAST | None = None) -> None:
        self.identifier = identifier
        super().__init__(parentAST)

    def emitCode(self) -> str:
        return f"\nL{self.identifier}:\n"

    def print(self) -> str:
        return f"Label({self.identifier})\n"

class COMMENT(AssemblerInstruction):
    def __init__(self, comment: str, parentAST: AssemblyAST | None = None) -> None:
        self.comment = comment
        super().__init__(parentAST)

    def emitCode(self) -> str:
        return f"\t# {self.comment}"

    def print(self) -> str:
        return f"\n# {self.comment}"

# Writes raw code into the assembly output.
class CODE(AssemblerInstruction):
    def __init__(self, asmbCode: str, parentAST: AssemblyAST | None = None) -> None:
        self.asmbCode = asmbCode
        super().__init__(parentAST)

    def emitCode(self) -> str:
        return self.asmbCode

    def print(self) -> str:
        return f"\n# __asm__\n{self.asmbCode}"

class PSH(AssemblerInstruction):
    def __init__(self, operand: AssemblerOperand, parentAST: AssemblyAST | None = None) -> None:
        self.operand = operand
        super().__init__(parentAST)

    def mapOperands(self, fn):
        self.operand = fn(self.operand)

    def getOperands(self) -> list[AssemblerOperand]:
        return [self.operand]

    def getUsedOperands(self) -> list[AssemblerOperand]:
        return [self.operand] + self.getAddressedRegisters(self.operand)

    def getUpdatedOperands(self) -> list[AssemblerOperand]:
        return []

    def secondPass(self):
        self.operand = self.convertFromPseudo(self.operand)

    def thirdPass(self) -> list[AssemblerInstruction]:
        if self.operand.assemblyType == AssemblyType.QUADWORD:
            if isinstance(self.operand, (Memory, Data)):
                # PSH cannot receive a memory address. Save the src into temporary register and then push it.
                # If it's a QUAD, do two PSH using intermediary registers.
                low = self.operand.createCopy()
                high = self.operand.createCopy()
                high.offset += 4

                movToRegLow = self.createChild(MOVE, AssemblyType.LONGWORD, low, Register(AssemblyType.LONGWORD, REG.R8))
                movToRegHigh = self.createChild(MOVE, AssemblyType.LONGWORD, high, Register(AssemblyType.LONGWORD, REG.R9))
                
                # Remember to push the high word first.
                pushFromRegHigh = self.createChild(PSH, Register(AssemblyType.LONGWORD, REG.R9))
                pushFromRegLow = self.createChild(PSH, Register(AssemblyType.LONGWORD, REG.R8))
                return movToRegLow.thirdPass() + movToRegHigh.thirdPass() + [pushFromRegHigh, pushFromRegLow]
            elif isinstance(self.operand, Immediate):
                # PSH cannot receive an immediate. Save the src into temporary register and then push it.
                # Split the 64-bit immediate in two 32-bit immediates.
                imm: int = int(self.operand.valueStr)
                lowVal = imm & 0xFFFFFFFF
                highVal = (imm >> 32) & 0xFFFFFFFF

                low = self.createConstant(TypeSpecifier.UINT, lowVal)
                high = self.createConstant(TypeSpecifier.UINT, highVal)

                movToRegLow = self.createChild(MOVE, AssemblyType.LONGWORD, low, Register(AssemblyType.LONGWORD, REG.R8))
                movToRegHigh = self.createChild(MOVE, AssemblyType.LONGWORD, high, Register(AssemblyType.LONGWORD, REG.R9))

                # Remember to push the high word first.
                pushFromRegHigh = self.createChild(PSH, Register(AssemblyType.LONGWORD, REG.R9))
                pushFromRegLow = self.createChild(PSH, Register(AssemblyType.LONGWORD, REG.R8))
                return movToRegLow.thirdPass() + movToRegHigh.thirdPass() + [pushFromRegHigh, pushFromRegLow]
        
        elif isinstance(self.operand, (Memory, Data, Immediate, LabeledImmediate)):
            # PSH cannot receive an immediate or memory. Save the src into temporary register and then push it.
            movToReg = self.createChild(MOVE, self.operand.assemblyType, self.operand, Register(self.operand.assemblyType, REG.R8))
            pushFromReg = self.createChild(PSH, Register(AssemblyType.LONGWORD, REG.R8))
            return movToReg.thirdPass() + [pushFromReg]

        return [self]

    def emitCode(self) -> str:
        return f"\tpsh\t{self.operand.emitCode()}\n"
    
    def print(self) -> str:
        return f"Push({self.operand})\n"

class POP(AssemblerInstruction):
    def __init__(self, operand: AssemblerOperand, parentAST: AssemblyAST | None = None) -> None:
        self.operand = operand
        super().__init__(parentAST)

    def mapOperands(self, fn):
        self.operand = fn(self.operand)

    def getOperands(self) -> list[AssemblerOperand]:
        return [self.operand]

    def getUsedOperands(self) -> list[AssemblerOperand]:
        return self.getAddressedRegisters(self.operand)

    def getUpdatedOperands(self) -> list[AssemblerOperand]:
        return [self.operand]

    def secondPass(self):
        self.operand = self.convertFromPseudo(self.operand)

    def thirdPass(self) -> list[AssemblerInstruction]:
        if self.operand.assemblyType == AssemblyType.QUADWORD and isinstance(self.operand, (Memory, Data)):
                # POP cannot receive a memory address. Save the src into temporary register and then push it.
                # If it's a QUAD, do two POP using intermediary registers.
                low = self.operand.createCopy()
                high = self.operand.createCopy()
                high.offset += 4

                # Remember the high word was pushed first, so the first to pop is the low word.
                popToRegLow = self.createChild(POP, Register(AssemblyType.LONGWORD, REG.R8))
                popToRegHigh = self.createChild(POP, Register(AssemblyType.LONGWORD, REG.R9))

                moveToLow = self.createChild(MOVE, AssemblyType.LONGWORD, Register(AssemblyType.LONGWORD, REG.R8), low)
                movToHigh = self.createChild(MOVE, AssemblyType.LONGWORD, Register(AssemblyType.LONGWORD, REG.R9), high)
                
                return [popToRegLow, popToRegHigh] + moveToLow.thirdPass() + movToHigh.thirdPass()
        
        elif isinstance(self.operand, (Memory, Data)):
            # POP cannot receive a memory. Save the src into temporary register and then push it.
            popFromReg = self.createChild(POP, Register(AssemblyType.LONGWORD, REG.R8))
            movToOp = self.createChild(MOVE, self.operand.assemblyType, Register(self.operand.assemblyType, REG.R8), self.operand)
            return [popFromReg] + movToOp.thirdPass()

        return [self]

    def emitCode(self) -> str:
        return f"\tpop\t{self.operand.emitCode()}\n"
    
    def print(self) -> str:
        return f"POP({self.operand})\n"

class FUN(AssemblerInstruction):
    def __init__(self, callArgument: str|Register, 
                 funcArgs: ClassifiedFuncArgs, retValues: ClassifiedReturnValues,
                 parentAST: AssemblyAST | None = None) -> None:
        self.callArgument = callArgument
        self.funcArgs = funcArgs
        self.retValues = retValues
        super().__init__(parentAST)

    def getUsedOperands(self) -> list[AssemblerOperand]:
        ret: list[AssemblerOperand] = []

        index: int = 1 if self.retValues.returnedInStack else 0
        for funcVal in self.funcArgs.general:
            if funcVal.asmbType == AssemblyType.QUADWORD:
                ret.append(Register(AssemblyType.LONGWORD, REG_ORDER[index]))
                ret.append(Register(AssemblyType.LONGWORD, REG_ORDER[index+1]))
                index += 2
            else:
                ret.append(Register(AssemblyType.LONGWORD, REG_ORDER[index]))
                index += 1

        if isinstance(self.callArgument, Register):
            ret.append(self.callArgument)

        return ret

    def getUpdatedOperands(self) -> list[AssemblerOperand]:
        # A function updates all caller-saved registers.
        MODIFIED_REGS = [REG.R0, REG.R1, REG.R2, REG.R3, REG.R4, REG.R5, REG.R6, REG.R7, REG.R8, REG.R9]

        ret: list[AssemblerOperand] = []
        for reg in MODIFIED_REGS:
            ret.append(Register(AssemblyType.QUADWORD, reg))

        return ret

    def emitCode(self) -> str:
        if isinstance(self.callArgument, str):
            # Call to the label. If the label does not exist, the linker will complain.
            return f"\tfun\t{self.callArgument}\n"
            
        elif isinstance(self.callArgument, Register):
            # Indirect call.
            return f"\tfun\t{self.callArgument.emitCode()}\n"
        
        else:
            raise ValueError()
    
    def print(self) -> str:
        return f'Call({self.callArgument})\n'

class RET(AssemblerInstruction):
    def __init__(self, parentAST: AssemblyAST | None = None) -> None:
        super().__init__(parentAST)

    def emitCode(self) -> str:
        ret  = f"\tmov\t%rsb, %rsp\n"
        ret += f"\tpop\t%rsb\n"
        ret += f"\tret\n"
        return ret

    def print(self) -> str:
        return "Return\n"

"""
OPERANDS
"""
class AssemblerOperand(AssemblyAST):
    def __init__(self, assemblyType: AssemblyType, parentAST: AssemblyAST | None = None) -> None:
        self.assemblyType = assemblyType
        super().__init__(parentAST)

    def firstPass(self):
        # Nothing to do when parsing.
        pass

    def secondPass(self):
        # Nothing to do in this case.
        pass

    def thirdPass(self):
        pass

    # Registers that must be read to compute this operand's address.
    def getAddressRegisters(self) -> list[Register]:
        return []

    def rewriteCoalesced(self, ds: DisjointSet) -> AssemblerOperand:
        return self

    @abstractmethod
    def createCopy(self) -> AssemblerOperand:
        pass

    @abstractmethod
    def emitCode(self) -> str:
        pass

    @abstractmethod
    def print(self) -> str:
        pass

class Register(AssemblerOperand):
    def __init__(self, assemblyType: AssemblyType, reg: REG, parentAST: AssemblyAST | None = None) -> None:
        self.reg = reg
        super().__init__(assemblyType, parentAST)

    def rewriteCoalesced(self, ds: DisjointSet) -> AssemblerOperand:
        new = ds.find(self.reg)
        assert isinstance(new, REG)
        return self if new == self.reg else Register(self.assemblyType, new)

    def createCopy(self) -> Register:
        return Register(self.assemblyType, self.reg, self.parent)

    def emitCode(self) -> str:
        ret = f"%{self.reg.value}"

        match self.assemblyType:
            case AssemblyType.LONGWORD:
                pass

            case AssemblyType.WORD:
                ret += "'w"

            case AssemblyType.BYTE:
                ret += "'b"

            case _:
                raise ValueError(f"Cannot emit code for register {self.reg} with assembly type {self.assemblyType.baseType}")

        return ret

    def print(self) -> str:
        return self.reg.value

class Immediate(AssemblerOperand):
    def __init__(self, value: TACValue, parentAST: AssemblyAST | None = None) -> None:
        self.value = value
        self.valueStr = self.value.print()

        if not self.value.isConstant:
            raise ValueError("Cannot create an Immediate operand from a not constant value")

        super().__init__(AssemblyType.fromTAC(self.value.valueType), parentAST)

    def createCopy(self) -> Immediate:
        return Immediate(self.value, self.parent)

    def emitCode(self) -> str:
        return f"${self.valueStr}"

    def print(self) -> str:
        return f"Imm({self.value})"

class LabeledImmediate(AssemblerOperand):
    def __init__(self, dataVar: Data, parentAST: AssemblyAST | None = None) -> None:
        self.dataVar = dataVar
        super().__init__(dataVar.assemblyType, parentAST)

    def createCopy(self) -> LabeledImmediate:
        return LabeledImmediate(self.dataVar, self.parent)

    def emitCode(self) -> str:
        return f"${self.dataVar.emitCode()}"

    def print(self) -> str:
        return f"Imm({self.dataVar.print()})"

# Stores a temporary variable from TAC into an imaginary register. Used for single variables.
class Pseudo(AssemblerOperand):
    def __init__(self, value: TACValue, parentAST: AssemblyAST | None = None, name: str|None = None) -> None:
        self.value = value
        self.name = name if name is not None else value.print()

        if self.value.isConstant:
            raise ValueError("Cannot create a Pseudo operand from a constant value")

        super().__init__(AssemblyType.fromTAC(self.value.valueType), parentAST)

    def rewriteCoalesced(self, ds: DisjointSet) -> AssemblerOperand:
        new = ds.find(self.name)
        if new == self.name:
            return self
        
        if isinstance(new, REG):
            return Register(self.assemblyType, new)
        
        # Another pseudo: keep this operand's type/value, only change the name.
        return Pseudo(self.value, self.parent, name=new)

    def createCopy(self) -> AssemblerOperand:
        return Pseudo(self.value, self.parent, self.name)

    def emitCode(self) -> str:
        raise ValueError("Should not emit code for a Pseudo")

    def print(self) -> str:
        return f"Pseudo({self.value})"

# Stores a temporary variable from TAC into memory. Used for arrays.
class PseudoMemory(AssemblerOperand):
    def __init__(self, asmbType: AssemblyType, name: str, offset: int, parentAST: AssemblyAST | None = None) -> None:
        self.name = name
        self.offset = offset
        
        super().__init__(asmbType, parentAST)

    def createCopy(self) -> PseudoMemory:
        return PseudoMemory(self.assemblyType, self.name, self.offset, self.parent)

    def emitCode(self) -> str:
        raise ValueError("Should not emit code for a PseudoMemory")

    def print(self) -> str:
        return f"PseudoMemory({self.name})"

# An operand stored in memory. 
# Can be used to load variables from the stack. In this case, REG = BP, which points to the end of 
# the reserved stack and some integer offset. Is also used to load pointers.
class Memory(AssemblerOperand):
    # This value is always negative!
    STACK_OFFSET: int = 0
    stackVariables: dict[str, Memory] = {}

    def __init__(self, assemblyType: AssemblyType, register: REG, offset: int, 
                 parentAST: AssemblyAST | None = None) -> None:
        self.register = Register(AssemblyType.LONGWORD, register)
        self.offset = offset
        super().__init__(assemblyType, parentAST)

    def rewriteCoalesced(self, ds: DisjointSet) -> AssemblerOperand:
        new = self.register.rewriteCoalesced(ds)
        assert isinstance(new, Register)
        return self if new is self.register else Memory(self.assemblyType, new.reg, self.offset, self.parent)

    def createCopy(self) -> Memory:
        return Memory(self.assemblyType, self.register.reg, self.offset, self.parent)

    def emitCode(self) -> str:
        if self.offset == 0:
            return f"({self.register.emitCode()})"
        else:
            return f"({self.register.emitCode()}){self.offset:+}"

    def print(self) -> str:
        return f"Memory({self.register}, {self.offset})"

    def getAddressRegisters(self) -> list[Register]:
        return [self.register]

    @staticmethod
    def restartStackVariables(startValue: int = 0):
        Memory.stackVariables.clear()
        Memory.STACK_OFFSET = startValue

    @staticmethod
    def convertToStackVariable(pseudo: Pseudo) -> Memory:
        if pseudo.name in Memory.stackVariables:
            return Memory.stackVariables[pseudo.name].createCopy()
        
        pseudoByteLen = pseudo.assemblyType.size
        alignment = pseudo.assemblyType.alignment
        Memory.STACK_OFFSET -= pseudoByteLen

        # ABI tells us to align 8 byte values to the next multiple of 8.
        # The same goes for 4 byte values, to next multiple of 4...
        # As an example, if I push an int and then a long:
        # - The int would be located at -4(%rsp), which is aligned (4 % 4 = 0).
        # - If the long is put at -12(%rsp) I would be failing the ABI (12 % 8 != 0). 
        #   It should go at -16(%rsp) and leave the bytes from -5 to -8 as padding.
        Memory.STACK_OFFSET = -(alignment * math.ceil((-Memory.STACK_OFFSET) / alignment))

        ret = Memory(pseudo.assemblyType, REG.RSB, Memory.STACK_OFFSET, pseudo.parent)
        Memory.stackVariables[pseudo.name] = ret
        return ret

    @staticmethod
    def convertToStackMemory(pseudo: PseudoMemory) -> Memory:
        # An array loaded in stack has its base address (position 0). Parting from this zero position
        # you calculate the variable value by adding the "byte offset" to its "base address". 
        if pseudo.name not in Memory.stackVariables:
            # Calculate the base address.
            pseudoByteLen = pseudo.assemblyType.size
            alignment = pseudo.assemblyType.alignment
            Memory.STACK_OFFSET -= pseudoByteLen

            Memory.STACK_OFFSET = -(alignment * math.ceil((-Memory.STACK_OFFSET) / alignment))

            base = Memory(pseudo.assemblyType, REG.RSB, Memory.STACK_OFFSET, pseudo.parent)
            Memory.stackVariables[pseudo.name] = base

        base = Memory.stackVariables[pseudo.name]
        return Memory(pseudo.assemblyType, REG.RSB, base.offset + pseudo.offset, pseudo.parent)

# Static or extern variables.
class Data(AssemblerOperand):
    def __init__(self, assemblyType: AssemblyType, identifier: str, offset: int,
                 parentAST: AssemblyAST | None = None) -> None:
        self.identifier = identifier
        self.offset = offset
        super().__init__(assemblyType, parentAST)

    def createCopy(self) -> Data:
        return Data(self.assemblyType, self.identifier, self.offset, self.parent)

    def emitCode(self) -> str:
        if self.offset == 0:
            return f"{self.identifier}"
        else:
            return f"{self.identifier}{self.offset:+}"

    def print(self) -> str:
        return f"Data({self.identifier})"

# [regA, regB, scale] -> regA + regB * scale
class Indexed(AssemblerOperand):
    def __init__(self, assemblyType: AssemblyType, base: Register, index: Register, scale: int,
                 parentAST: AssemblyAST | None = None) -> None:
        self.base = base
        self.index = index
        self.scale = scale

        if scale < -2147483648 or scale > 2147483647:
             raise ValueError("Scale is out of limits")

        super().__init__(assemblyType, parentAST)

    def rewriteCoalesced(self, ds: DisjointSet) -> AssemblerOperand:
        newBase = self.base.rewriteCoalesced(ds)
        newIndex = self.index.rewriteCoalesced(ds)
        assert isinstance(newBase, Register)
        assert isinstance(newIndex, Register)
        return Indexed(self.assemblyType, newBase, newIndex, self.scale, self.parent)

    def createCopy(self) -> Indexed:
        return Indexed(self.assemblyType, self.base, self.index, self.scale, self.parent)

    def emitCode(self) -> str:
        return f"[{self.base.emitCode()}, {self.index.emitCode()}, {self.scale}]"

    def print(self) -> str:
        return f"Indexed({self.base}, {self.index}, {self.scale})"

    def getAddressRegisters(self) -> list[Register]:
        return [self.base, self.index]

"""
xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
REGISTER ALLOCATOR
xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
"""

# Do not use these registers during the register allocation process. These registers are removed 
# from the base graphs as they are used in intermediary processes.
UNUSED_REGISTERS: list[REG] = [REG.RSB, REG.RSP, REG.R8, REG.R9, REG.OP1, REG.OP2]

class RegisterAllocator:
    def __init__(self, instructions: list[AssemblerInstruction], retValues: ClassifiedReturnValues) -> None:
        self.instructions: list[AssemblerInstruction] = instructions
        self.retValues = retValues
        self.calleeSavedRegisters: set[REG]|None = None

        # Static variables cannot be substituted.
        self.excludedPseudo: set[str] = set(TACStaticVariable.staticVariables.keys())

        # Variables already stored in the stack cannot be replaced.
        self.excludedPseudo |= set(Memory.stackVariables.keys())
        
        # Aliased static variables cannot be substituted.
        for inst in self.instructions:
            if isinstance(inst, OFS) and isinstance(inst.src, (Pseudo, PseudoMemory)):
                self.excludedPseudo.add(inst.src.name)

            for op in inst.getOperands():
                if isinstance(op, Pseudo) and op.assemblyType.size > 4:
                    self.excludedPseudo.add(op.name)

    def allocateRegisters(self) -> list[AssemblerInstruction]:
        while True:
            interferenceGraph_int = self._buildGraph()
            coalescedRegs = self._coalesce(interferenceGraph_int)
            if coalescedRegs.nothingWasCoalesced():
                break
            self.instructions = self._rewriteCoalesced(coalescedRegs)

        interferenceGraph_int.calculateSpillCosts(self.instructions, self.excludedPseudo)
        interferenceGraph_int.colorGraph()
        intRegisterMap, self.calleeSavedRegisters = self._createRegisterMap(interferenceGraph_int)

        return self._cleanInstructionList(self._substitutePseudo(intRegisterMap))

    def _coalesce(self, g: InterferenceGraph) -> DisjointSet:
        coalescedRegs = DisjointSet()

        for inst in self.instructions:
            if not isinstance(inst, (MOV, MOVE)):
                continue

            if isinstance(inst.src, Pseudo):
                src = inst.src.name
            elif isinstance(inst.src, Register):
                src = inst.src.reg
            else: 
                continue

            if isinstance(inst.dst, Pseudo):
                dst = inst.dst.name
            elif isinstance(inst.dst, Register):
                dst = inst.dst.reg
            else: 
                continue

            src = coalescedRegs.find(src)
            dst = coalescedRegs.find(dst)

            if  src in g.nodesByID \
                and dst in g.nodesByID \
                and src != dst \
                and src not in g.nodesByID[dst].neighbors \
                and self._isColesceable(g, src, dst) \
            :
                if isinstance(src, REG):
                    toKeep = src
                    toMerge = dst
                else:
                    toKeep = dst
                    toMerge = src

                coalescedRegs.union(toMerge, toKeep)
                g.mergeNodes(toMerge, toKeep)

        return coalescedRegs

    def _isColesceable(self, g: InterferenceGraph, src: REG|str, dst: REG|str) -> bool:
        if self._briggsTest(g, src, dst):
            return True

        if isinstance(src, REG):
            return self._georgeTest(g, src, dst)

        if isinstance(dst, REG):
            return self._georgeTest(g, dst, src)
        
        return False

    def _briggsTest(self, g: InterferenceGraph, src: REG|str, dst: REG|str) -> bool:
        significantNeighbors: int = 0

        combinedNeighbors = g.nodesByID[src].neighbors | g.nodesByID[dst].neighbors
        for n in combinedNeighbors:
            nNode = g.nodesByID[n]
            degree = g.getUnprunedDegree(nNode)
            if src in nNode.neighbors and dst in nNode.neighbors:
                degree -= 1
            if degree >= g.k:
                significantNeighbors += 1
        
        return significantNeighbors < g.k

    def _georgeTest(self, g: InterferenceGraph, hardReg: REG, pseudo: REG|str) -> bool:
        pseudoNode = g.nodesByID[pseudo]
        for n in pseudoNode.neighbors:
            nNode = g.nodesByID[n]
            if hardReg in nNode.neighbors:
                continue
            if g.getUnprunedDegree(nNode) < g.k:
                continue
            return False

        return True

    def getCalleeSavedRegisters(self) -> list[REG]:
        assert self.calleeSavedRegisters is not None, "Call first allocateRegisters()"
        # Return it as a list so that they maintain order and they can be pushed and popped in a
        # known order.
        return list(self.calleeSavedRegisters)

    def _buildGraph(self) -> InterferenceGraph:
        interferenceGraph = InterferenceGraph.BASE_GRAPH()
        retValues = self.retValues.general

        # Add the pseudo register operands from the instruction list. Skip static variables as they 
        # should always be read from memory.
        for inst in self.instructions:
            for op in inst.getOperands():
                if isinstance(op, Pseudo) and op.name not in self.excludedPseudo:
                    interferenceGraph.addPseudoRegister(op)

        # Analyze liveness of nodes.
        cfg = ControlFlowGraph(self.instructions)
        
        # Based on the classified return values, pass the proper return registers.
        retLiveRegs: set[REG|str] = set()
        for val in retValues:
            for reg in val.associatedRegs:
                retLiveRegs.add(reg)

        cfg.calculateLiveRegisters(retLiveRegs, self.excludedPseudo)

        # Use the liveness information to create the edges of the graph.
        for node in cfg.nodes.values():
            if node.nodeID < 0:
                # If the node is the entry or exit node...
                continue

            for inst in node.instructions:
                for live in inst.liveRegisters:
                    if isinstance(inst, (MOV, MOVE)) and (
                        (isinstance(inst.src, Register) and live == inst.src.reg) or \
                        (isinstance(inst.src, Pseudo) and live == inst.src.name)
                    ):
                        # Skips the edge of a MOV between source and destination.
                        continue

                    for upd in inst.getUpdatedOperands():
                        if isinstance(upd, Register) and upd.reg not in UNUSED_REGISTERS:
                            updNode = upd.reg
                        elif isinstance(upd, Pseudo) and upd.name not in self.excludedPseudo:
                            updNode = upd.name
                        else:
                            continue

                        if live != updNode:
                            interferenceGraph.addEdge(live, updNode)

        return interferenceGraph

    def _createRegisterMap(self, coloredGraph: InterferenceGraph) -> tuple[dict[str, REG], set[REG]]:
        # Find the color of hard registers.
        colorMap: dict[int, REG] = {}
        for node in coloredGraph.nodes:
            if isinstance(node.id, REG):
                assert node.color is not None
                colorMap[node.color] = node.id

        # Convert pseudo to hard registers. Calculate the callee saved registers too being used by 
        # the substituted pseudo operands.
        registerMap: dict[str, REG] = {}
        calleeSavedRegisters: set[REG] = set()
        for node in coloredGraph.nodes:
            if isinstance(node.id, str):
                # This is a pseudo value (the id is a string).
                if node.color is not None:
                    hardReg = colorMap[node.color]
                    registerMap[node.id] = hardReg
                    if hardReg.isCalleeSaved():
                        calleeSavedRegisters.add(hardReg)

        return registerMap, calleeSavedRegisters

    def _rewriteCoalesced(self, coalescedRegs: DisjointSet) -> list[AssemblerInstruction]:
        return [inst for inst in self.instructions if not inst.rewriteCoalesced(coalescedRegs)]

    def _substitutePseudo(self, registerMap: dict[str, REG]) -> list[AssemblerInstruction]:
        return [inst for inst in self.instructions if not inst.replacePseudo(registerMap)]

    def _cleanInstructionList(self, dirty: list[AssemblerInstruction]) -> list[AssemblerInstruction]:
        ret: list[AssemblerInstruction] = []
        lastComment: COMMENT|None = None
        
        for inst in dirty:
            if isinstance(inst, COMMENT):
                # Get the latest label in a row.
                lastComment = inst
                continue

            if isinstance(inst, LABEL):
                # There cannot be a comment before a label.
                lastComment = None

            if lastComment is not None:
                ret.append(lastComment)
                lastComment = None

            ret.append(inst)

        return ret

class DisjointSet:
    def __init__(self) -> None:
        self.mergeMap: dict[REG|str, REG|str] = {}

    def union(self, a: REG|str, b: REG|str):
        self.mergeMap[a] = b

    def find(self, r: REG|str) -> REG|str:
        # If a is merged with b, and b with c, find(a) will return c.
        root = r
        while root in self.mergeMap:
            root = self.mergeMap[root]

        while r in self.mergeMap and self.mergeMap[r] != root:
            self.mergeMap[r], r = root, self.mergeMap[r]

        return root

    def nothingWasCoalesced(self) -> bool:
        return len(self.mergeMap) == 0

@dataclass
class RegAllocNode:
    id: REG|str
    neighbors: set[REG|str]         = field(default_factory=set)
    spillCost: float                = 0.0
    color: int|None                 = None
    pruned: bool                    = False

class InterferenceGraph:
    def __init__(self, nodes: list[RegAllocNode], k: int) -> None:
        self.nodes = nodes
        self.nodesByID: dict[REG|str, RegAllocNode] = {node.id : node for node in nodes}
        # Number of colors to color the graph. Is the number of hard registers available.
        self.k = k

    def addPseudoRegister(self, pseudo: Pseudo):
        # Check that the pseudo register is not in the graph yet.
        if pseudo.name in self.nodesByID:
            return

        allocNode = RegAllocNode(id=pseudo.name)
        self.nodes.append(allocNode)
        self.nodesByID[pseudo.name] = allocNode

    def addEdge(self, node1: REG|str, node2: REG|str):
        n1 = self.nodesByID.get(node1)
        n2 = self.nodesByID.get(node2)

        assert n1 is not None, f"Could not find {node1} inside the InterferenceGraph"
        assert n2 is not None, f"Could not find {node2} inside the InterferenceGraph"
        
        n1.neighbors.add(n2.id)
        n2.neighbors.add(n1.id)

    def mergeNodes(self, fromNode: REG|str, toNode: REG|str):
        x = self.nodesByID.get(fromNode)
        assert x is not None, f"Could not find {fromNode} inside the InterferenceGraph"
        assert toNode in self.nodesByID, f"Could not find {toNode} inside the InterferenceGraph"

        for neighbor in list(x.neighbors):
            nNode = self.nodesByID[neighbor]
            nNode.neighbors.discard(fromNode)
            if neighbor != toNode:
                self.addEdge(toNode, neighbor)

        self.nodes.remove(x)
        del self.nodesByID[fromNode]

    def calculateSpillCosts(self, instructions: list[AssemblerInstruction], excludedPseudo: set[str]):
        for inst in instructions:
            # TODO: Implement loop detection. At the moment, variables get its spill cost by the 
            # number of times they appear inside code, but if they're inside a loop they should be
            # accounted for a lot more.
            for op in inst.getOperands():
                # Only calculate for non-static Pseudo. REG have inf spill (they cannot be spilled).
                if isinstance(op, Pseudo) and op.name not in excludedPseudo:
                    node = self.nodesByID.get(op.name)
                    assert node is not None, f"Could not find {op} inside the InterferenceGraph"

                    node.spillCost += 1.0

    def colorGraph(self):
        stack: list[RegAllocNode] = []

        # Remove nodes from the graph until none is left.
        unprunedNodes = [n for n in self.nodes if not n.pruned]
        while len(unprunedNodes) > 0:
            chosenNode: RegAllocNode|None = None
            for n in unprunedNodes:
                if self.getUnprunedDegree(n) < self.k:
                    # We can prune this node as it can be easily colored by the degree < k rule.
                    chosenNode = n
                    break

            if chosenNode is None:
                # We couldn't prune a node so we'll need to spill one candidate. We'll use the spill 
                # cost divided by the degree of the node as a spilling metric.
                minimalSpillMetric = float("inf")
                for n in unprunedNodes:
                    spillMetric = n.spillCost / max(self.getUnprunedDegree(n), 1)
                    if spillMetric < minimalSpillMetric:
                        chosenNode = n
                        minimalSpillMetric = spillMetric

            assert chosenNode is not None
            chosenNode.pruned = True
            stack.append(chosenNode)
            unprunedNodes.remove(chosenNode)

        # Color the nodes in order.
        while len(stack) > 0:
            node = stack.pop()

            # Get the used colors by the neighbors. Those colors are taken.
            usedColors: set[int] = {
                color
                for neighborID in node.neighbors
                if (color := self.nodesByID[neighborID].color) is not None
            }
            # Get all free colors from 0 to k-1.
            availableColors: list[int] = [c for c in range(self.k) if c not in usedColors]

            if len(availableColors) > 0:
                if isinstance(node.id, REG) and node.id.isCalleeSaved():
                    node.color = max(availableColors)
                else:
                    node.color = min(availableColors)

                node.pruned = False

            # Else the node is kept as a spill and stays pruned (it will be converted into a stack 
            # variable).

    def getUnprunedDegree(self, n: RegAllocNode) -> int:
        # Get the number of unpruned neighbors of a node.
        return sum(1 for nid in n.neighbors if not self.nodesByID[nid].pruned)

    def print(self, showNeighbors: bool = True) -> str:
        ordered = sorted(self.nodes, key=lambda n: str(n.id))

        lines: list[str] = [
            f"=== InterferenceGraph (k={self.k}, nodes={len(ordered)}) ===",
            f"{'NODE':<18} {'DEG':>4} {'SPILL':>8} {'COLOR':>6} {'PRUNED':<6}",
            "-" * 68,
        ]

        conflicts: list[str] = []

        for node in ordered:
            deg = len(node.neighbors)
            colorStr = "-" if node.color is None else str(node.color)
            prunedStr = "yes" if node.pruned else "no"

            if node.color is not None:
                for neighborID in sorted(node.neighbors, key=str):
                    nb = self.nodesByID.get(neighborID)
                    if nb is not None and nb.color == node.color:
                        conflicts.append(f"{node.id} and {neighborID} both have color {node.color}")

            lines.append(
                f"{str(node.id):<18} {deg:>4} {node.spillCost:>8.2f} {colorStr:>6} {prunedStr:<6}"
            )

            if showNeighbors:
                nb_list = ", ".join(str(x) for x in sorted(node.neighbors, key=str))
                lines.append(f"    neighbors: [{nb_list}]")

        if conflicts:
            lines.append("-" * 68)
            lines.append("COLOR CONFLICTS DETECTED:")
            for c in conflicts:
                lines.append(f"  ! {c}")

        output = "\n".join(lines)
        return output

    @classmethod
    def BASE_GRAPH(cls) -> InterferenceGraph:
        REG_NODES: list[REG] = [REG.R0, REG.R1, REG.R2, REG.R3, REG.R4, REG.R5, REG.R6, REG.R7, REG.R10, REG.R11] 

        # All nodes are connected to each other as they are not compatible between each other.
        nodes: list[RegAllocNode] = []
        for reg in REG_NODES:
            node = RegAllocNode(
                id=reg,
                neighbors={r for r in REG_NODES if r != reg},
                # Hard registers cannot be spilled.
                spillCost=float("inf")
            )
            nodes.append(node)

        return InterferenceGraph(nodes, k=len(REG_NODES))

"""
xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
CONTROL FLOW NODE
xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
Used to calculate the edges of the interference graph. Closely related to the Dead Store Elimination
code from the TAC_optimizer.
"""
@dataclass(eq=False)
class ControlFlowNode:
    nodeID: int
    instructions: list[AssemblerInstruction]    = field(default_factory=list)
    predecessors: set[int]                      = field(default_factory=set)
    successors: set[int]                        = field(default_factory=set)

    # For the liveness analysis algorithm:
    # Stores the registered values that are alive at the start of the node's instruction.
    liveRegisters: set[REG|str]              = field(default_factory=set)

    def connectSuccessor(self, successor: ControlFlowNode):
        self.successors.add(successor.nodeID)
        successor.predecessors.add(self.nodeID)

    def __hash__(self) -> int:
        return hash(self.nodeID)

    # Returns the first instruction, which is usually a label.
    def getInitiator(self) -> AssemblerInstruction|None:
        return self.instructions[0] if len(self.instructions) > 0 else None

    # Returns the last instruction, which usually dictates the jump.
    def getTerminator(self) -> AssemblerInstruction|None:
        return self.instructions[-1] if len(self.instructions) > 0 else None

    # Starting from the latest instruction in the node, annotate which variables are alive just
    # before each instruction. 
    def anotateLiveRegisters(self, endLiveRegisters: set[REG|str], excludedPseudo: set[str]):
        liveRegisters = endLiveRegisters

        for inst in reversed(self.instructions):
            inst.liveRegisters = set(liveRegisters)

            updated = inst.getUpdatedOperands()
            for op in updated:
                if isinstance(op, Pseudo) and op.name in liveRegisters:
                    liveRegisters.remove(op.name)
                elif isinstance(op, Register) and op.reg in liveRegisters:
                    liveRegisters.remove(op.reg)

            used = inst.getUsedOperands()
            for op in used:
                if isinstance(op, Pseudo) and op.name not in excludedPseudo:
                    liveRegisters.add(op.name)
                elif isinstance(op, Register) and op.reg not in UNUSED_REGISTERS:
                    liveRegisters.add(op.reg)

        self.liveRegisters = liveRegisters

class ControlFlowGraph:
    def __init__(self, insts: list[AssemblerInstruction]) -> None:
        self.entryNode = ControlFlowNode(-1)
        self.exitNode  = ControlFlowNode(-2)

        self.nodes, self.names = self._createNodes(insts)
        self._connectAllNodes()

    def toInstructionList(self) -> list[AssemblerInstruction]:
        ret: list[AssemblerInstruction] = []
        for nodeID in sorted(self.nodes.keys()):
            ret.extend(self.nodes[nodeID].instructions)
        return ret
    
    # Traverse the graph in using Depth First Search (DFS).
    # Returns a list of all the visited node's IDs in postorder (the children are added before the 
    # parent).
    #       A
    #     /   \   
    #    B     C        -> [D, B, C, A]
    #     \   /
    #       D
    def traverse(self) -> list[int]:
        # Use the set to keep track of visited nodes, for O(1) search.
        visitedNodesSet: set[int] = set()
        # Use the list to keep track of the order.
        orderedNodes: list[int] = []

        def postorder(nodeId: int):
            # The node is now visited.
            visitedNodesSet.add(nodeId)
            # Order the successors.
            for succ in self._getNodeByID(nodeId).successors:
                if succ not in visitedNodesSet:
                    postorder(succ)
            # When the successors have been added, add the current node.
            orderedNodes.append(nodeId)

        postorder(self.entryNode.nodeID)
        return orderedNodes

    def _createNodes(self, insts: list[AssemblerInstruction]) -> tuple[dict[int, ControlFlowNode], dict[str, int]]:
        # Key: ID of the node. Value: the node.
        nodes: dict[int, ControlFlowNode] = {}
        # Key: the name of the node (the top label). Value: the node.
        names: dict[str, int] = {}

        currentNode = ControlFlowNode(0)
        for inst in insts:
            if isinstance(inst, LABEL):
                # If there's a current node, it is being closed by this label. Time to create a new
                # one, whose first instruction will be the LABEL.
                if len(currentNode.instructions) > 0:
                    nodes[len(nodes)] = currentNode
                
                currentNode = ControlFlowNode(len(nodes))
                currentNode.instructions.append(inst)

                # Associate label name with the new node's ID.
                names[inst.identifier] = currentNode.nodeID

            elif isinstance(inst, (JMP, BRANCH, RET)):
                # This is the last instruction of the current node.
                currentNode.instructions.append(inst)
                nodes[len(nodes)] = currentNode

                currentNode = ControlFlowNode(len(nodes))

            else:
                currentNode.instructions.append(inst)

        # Close the final node.
        if len(currentNode.instructions) > 0:
            nodes[len(nodes)] = currentNode

        return (nodes, names)
    
    # Connects the nodes by setting their predecessor and successors.
    def _connectAllNodes(self):
        # First, connect the entry node with the first node of the list.
        self.entryNode.connectSuccessor(self.nodes[0])

        # Then, connect all nodes.
        for id, node in self.nodes.items():
            if id == len(self.nodes) - 1:
                nextNode = self.exitNode
            else:
                nextNode = self.nodes[id + 1]

            # Depending on the latest instruction in the node...
            finalInst = node.getTerminator()
            match finalInst:
                case RET():
                    node.connectSuccessor(self.exitNode)
                case JMP():
                    # Connect the target node with the current one. Use the name of the tag to do 
                    # so.
                    targetNode = self.nodes[self.names[finalInst.identifier]]
                    node.connectSuccessor(targetNode)
                case BRANCH():
                    # Connect to the target node and the next one, the target will be reached in 
                    # case the condition is met, and the next node otherwise.
                    targetNode = self.nodes[self.names[finalInst.identifier]]
                    node.connectSuccessor(targetNode)

                    if finalInst.condition != ConditionCode.UNCONDITIONAL:
                        node.connectSuccessor(nextNode)
                case _:
                    node.connectSuccessor(nextNode)

    def _getNodeByID(self, id: int) -> ControlFlowNode:
        if id == -1:
            return self.entryNode
        if id == -2:
            return self.exitNode
        
        if id not in self.nodes:
            raise ValueError(f"Node with id {id} does not exist")

        return self.nodes[id]

    def _calculateLiveRegistersFromNode(self, node: ControlFlowNode) -> set[REG|str]:
        successorList = [self._getNodeByID(id) for id in list(node.successors)]
        
        # All registers which are alive at the start of the successors must be alive at the end of 
        # the parent node. 
        liveRegs: set[REG|str] = set()
        for succ in successorList:
            liveRegs |= succ.liveRegisters

        return liveRegs
    
    def calculateLiveRegisters(self, returnLiveRegs: set[REG|str], excludedPseudo: set[str]):
        nodeStack: list[ControlFlowNode] = []

        # We'll be analyzing the nodes in postorder. This makes sure that we'll normally operate on 
        # a block with all successors liveness calculated.
        for nodeID in reversed(self.traverse()):
            if nodeID < 0:
                # Skip the entry and exit blocks.
                continue
            node = self._getNodeByID(nodeID)
            nodeStack.append(node)

        # The return value registers are live on the exit node.
        self.exitNode.liveRegisters = returnLiveRegs

        # Operate until there are no more changes in the nodes.
        while len(nodeStack) > 0:
            node = nodeStack.pop()
            # Store the current live variables.
            startingliveRegisters = node.liveRegisters
            # Calculate the live registers with the current graph information.
            liveRegisters = self._calculateLiveRegistersFromNode(node)
            node.anotateLiveRegisters(liveRegisters, excludedPseudo)

            if startingliveRegisters != node.liveRegisters:
                # The current analysis changed this node, therefore, all predecessors have to be 
                # recalculated. Only add them if they're not in the stack.
                for succID in node.predecessors:
                    if succID < 0: 
                        continue
                    succ = self._getNodeByID(succID)
                    if succ not in nodeStack:
                        nodeStack.insert(0, succ)
