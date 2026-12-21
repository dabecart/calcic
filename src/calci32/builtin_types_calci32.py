"""
builtin_types_calci32.py

Special types which cannot be declared on code files and are built-in the compiler. These types are
specially designed for the CALCI32 architecture.

calcic. Written by @dabecart, 2026.
"""

from __future__ import annotations

from src.calcic_types import *
from src.parser import Context
from src.global_context import globalContext

class BuiltInTypes_calci32:
    def __init__(self, ctx: Context) -> None:
        self.context = ctx

        # Initialize the context built-in types.
        globalContext.builtInTypes.va_list = self.builtIn_va_list()

    def builtIn_va_list(self) -> DeclaratorType:
        """
        typedef struct {
            unsigned int reg_offset;
            void *overflow_arg_area;
            void *reg_save_area;
        } va_list[1];
        
        This struct is defined internally as __builtin_va_list.
        """

        # Anonymous struct inside the typedef.
        originalIdentifier = "__builtin_va_list.anon"
        mangledIdentifier = self.context.mangleIdentifier(originalIdentifier)
        byteSize = 12
        alignment = 4
        members = [
            ParameterInformation(TypeSpecifier.UINT.toBaseType(), "reg_offset", offset=0),
            ParameterInformation(PointerDeclaratorType(TypeSpecifier.VOID.toBaseType()), 'overflow_arg_area', offset=4),
            ParameterInformation(PointerDeclaratorType(TypeSpecifier.VOID.toBaseType()), 'reg_save_area', offset=8)
        ]
        t = TypeSpecifier.STRUCT(originalIdentifier, mangledIdentifier, byteSize, alignment, members)
        self.context.addStruct(originalIdentifier, mangledIdentifier, t)
        self.context.completeStruct(originalIdentifier, byteSize, alignment, members)

        # Array type.
        arrT = ArrayDeclaratorType(t.toBaseType(), 1, undimensioned=False)

        # Setup the typedef.
        arrIdentifier = "__builtin_va_list"
        arrMangledIdentifier = self.context.mangleIdentifier(arrIdentifier)
        arrT.setAlias(arrIdentifier)
        self.context.addTypedefIdentifier(arrIdentifier, arrMangledIdentifier, arrT)

        return arrT
