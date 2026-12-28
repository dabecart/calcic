"""
calcic.py

Entry point of the compiler. Handles command arguments, input routes and subcalls to the 
preprocessor and linker.

calcic. Written by @dabecart, 2026.
"""

import argparse
import subprocess
import os
import traceback
import sys
import tempfile
from pathlib import Path

from src import lexer, parser, TAC
from src import TAC_optimizer as optimizer
from src.builtin.builtin_functions import BuiltInFunctions
from src.global_context import globalContext, TargetArchitectures
from src.calcic_types import TypeSpecifier

from src.x64 import builtin_types_x64
from src.x64 import assembler_x64
from src.calci32 import builtin_types_calci32
from src.calci32 import assembler_calci32

def splitCombinedArguments(argv, initialValues: set):
    processedArgs = []
    for arg in argv:
        if arg.startswith('-') and not arg.startswith('--') and len(arg) > 2:
            opt = arg[1]
            rest = arg[2:]
            if opt in initialValues:
                processedArgs.append('-' + opt)
                processedArgs.append(rest)
            else:
                # Leave bundled flags like -abc as they are
                for ch in arg[1:]:
                    processedArgs.append('-' + ch)
        else:
            processedArgs.append(arg)
    return processedArgs

def main() -> None:
    argParser = argparse.ArgumentParser(
                            prog='calcic',
                            description='A basic C99 compiler.',
                            epilog='Written by @dabecart, 2025.')
    argParser.add_argument('input_file',
                           type=str)
    argParser.add_argument('-o',
                           help="Place the output into <OUTPUT>.",
                           metavar="OUTPUT",
                           dest="output")
    argParser.add_argument("-c",
                           help="Compile and assemble, but do not link. Generates a .o file.",
                           action="store_true",
                           dest="generate_object")
    argParser.add_argument("-S",
                           help="Compile but don't assemble. Generates a .s file.",
                           action="store_true",
                           dest="generate_assembly")
    argParser.add_argument("-l",
                           type=str,
                           help="Link a library.",
                           dest="library",
                           action="append")
    argParser.add_argument("-g",
                           help="Generate debug information.",
                           action="store_true",
                           dest="debug")
    argParser.add_argument("-v", "--verbose",
                           help="Prints insightful information.",
                           action="count",
                           default=0)
    argParser.add_argument("-O", "--optimize",
                           help="Enables all optimizations. You can specify the number of iterations of the optimization algorithm.",
                           type=int, 
                           choices=range(1, optimizer.MAX_ITERATION_STEPS + 1), 
                           metavar="ITERS",
                           nargs='?', const=optimizer.MAX_ITERATION_STEPS, default=0)
    argParser.add_argument("-m", "--march",
                           help="Select the target architecture.",
                           dest="architecture",
                           choices=[e.value for e in TargetArchitectures],
                           default=TargetArchitectures.x64.value)
    argParser.add_argument("--nostdlib",
                           help="Do not include the calcic libc to the generated program.",
                           action="store_true")
    argParser.add_argument("--nostartfiles",
                           help="Do not include the program entry to the generated program.",
                           action="store_true")
    argParser.add_argument("-T",
                           help="Use a linker <FILE> to describe the layout of the program.",
                           type=str,
                           default=None,
                           metavar="FILE",
                           dest="layout")
    argParser.add_argument("-D",
                           help="Define a preprocessor macro.",
                           action="append",
                           metavar="MACRO[=VALUE]",
                           dest="defines")

    # Test options.
    argParser.add_argument('--lex',
                           help="Only runs the lexer.",
                           action="store_true")
    argParser.add_argument('--parse',
                           help="Runs the lexer and then the parser.",
                           action="store_true")
    argParser.add_argument('--validate',
                           help="Runs the lexer and then the parser.",
                           action="store_true")
    argParser.add_argument('--tac',
                           help="Runs the lexer and the parser and converts to Three Address Code (TAC).",
                           action="store_true")
    argParser.add_argument("--codegen",
                           help="Performs lexing, parsing and assembly generation.",
                           action="store_true")
    argParser.add_argument("--fold-constants",
                           help="Enables constant folding.",
                           action="store_true")
    argParser.add_argument("--propagate-copies",
                           help="Enables copy propagation.",
                           action="store_true")
    argParser.add_argument("--eliminate-unreachable-code",
                           help="Enables unreachable code elimination.",
                           action="store_true")
    argParser.add_argument("--eliminate-dead-stores",
                           help="Enables dead store elimination.",
                           action="store_true")
    
    args = argParser.parse_args(splitCombinedArguments(sys.argv[1:], {'l', 'D'}))

    inputFile: str = args.input_file
    if not os.path.exists(inputFile):
        print(f"File {inputFile} does not exist", file=sys.stderr)
        exit(1)

    inputFileBasename: str = inputFile.rsplit(".", 1)[0]

    # Libraries folder.
    calcicFolder: Path = Path(__file__).parent.parent.resolve()
    libPath: Path = calcicFolder / "lib"

    # Set the architecture of the global context.
    arch = TargetArchitectures(args.architecture)
    globalContext.setArchitecture(arch)

    if args.optimize > 0 and args.debug:
        print(f"Cannot optimize program and generate debug information.", file=sys.stderr)
        exit(1)
    globalContext.addDebugInfo = args.debug

    isInputAssemblyFile: bool = inputFile.endswith((".s", ".S"))

    assemblyFile: str
    if isInputAssemblyFile:
        assemblyFile = inputFile
    elif args.generate_assembly:
        if args.output is not None:
            assemblyFile = args.output
        else:
            assemblyFile = f"{inputFileBasename}.s"
    elif globalContext.useTemporaryFiles:
        # Generate a temporary file to store the assembly code.
        fd, assemblyFile = tempfile.mkstemp(suffix = ".s")
        # Close the file, we only want the route.
        os.close(fd)
    else:
        assemblyFile = f"{inputFileBasename}.s"

    if not isInputAssemblyFile:
        """
        xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
        PREPROCESSOR
        xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
        """
        if globalContext.useTemporaryFiles:
            # Generate a temporary file to store the preprocessed code.
            fd, preprocessedOutput = tempfile.mkstemp(suffix = ".i")
            # Close the file, we only want the route.
            os.close(fd)
        else:
            preprocessedOutput = f"{inputFileBasename}.i"
            
        # Use the calcic standard libraries and not the GCC's.
        preprocessCommand: list[str] = ["gcc", "-E", inputFile, "-o", preprocessedOutput]
        # Add the passed defines.
        if args.defines:
            preprocessCommand += [f"-D{passedDef}" for passedDef in args.defines]
        if not globalContext.useGCCLibraries:
            # Set the lib/headers folder as a system directory for the preprocessor.
            preprocessCommand += ["-nostdinc",
                                  "-isystem", str(libPath / "headers")]
            # Add the subfolders inside the arch headers folder (included itself).
            archHeadersFolder: Path = libPath / "headers" / "arch" / arch.value
            archHeadersSubolders = [root for root, _, _ in os.walk(str(archHeadersFolder))]
            for p in archHeadersSubolders:
                preprocessCommand += ["-isystem", str(p)]

        preprocessStatus = subprocess.run(preprocessCommand)
        retCode = preprocessStatus.returncode

        if retCode != 0:
            exit(retCode)

        """
        xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
        LEXER
        xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
        """
        try:
            tokens = lexer.lex(preprocessedOutput)
            if args.verbose >= 4:
                print(f"Tokens:\n{tokens}\n")
        except Exception as e:
            os.remove(preprocessedOutput)
            print(f"Lexer exception:\n{e}", file=sys.stderr)
            if args.verbose:
                print(traceback.format_exc(), file=sys.stderr)
            exit(1)

        os.remove(preprocessedOutput)

        if args.lex:
            exit(0)

        # The global context stores variables used on all stages of the compiler.
        # Add the built-in function handlers to the global context.
        BuiltInFunctions.connectHandlersToContext(globalContext)

        """
        xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
        PARSER
        xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
        """
        try:
            # Create the context.
            context = parser.Context()
            
            # Add built-in types to the context before parsing. Set the ADDRESS type.
            match arch:
                case TargetArchitectures.x64:
                    builtin_types_x64.BuiltInTypes_x64(context)
                    TypeSpecifier.ARCH_INT = TypeSpecifier.LONG
                    TypeSpecifier.ARCH_UINT = TypeSpecifier.ULONG

                case TargetArchitectures.calci32:
                    builtin_types_calci32.BuiltInTypes_calci32(context)
                    TypeSpecifier.ARCH_INT = TypeSpecifier.INT
                    TypeSpecifier.ARCH_UINT = TypeSpecifier.UINT

                case _:
                    raise ValueError()
            
            # Parse the program.
            program = parser.Program(tokens, context)
            if len(tokens) > 0:
                raise ValueError("Missing tokens out of the program")
            
            if args.verbose:
                print(f"Parser:\n{program}")
        except Exception as e:
            print(f"Parser exception:\n{e}", file=sys.stderr)
            if args.verbose:
                print(traceback.format_exc(), file=sys.stderr)
            exit(1)

        if args.parse or args.validate:
            exit(0)

        """
        xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
        Three Address Code (TAC)
        xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
        """
        try:
            tacProgram = TAC.TACProgram(program)
        except Exception as e:
            print(f"TAC exception:\n{e}", file=sys.stderr)
            if args.verbose:
                print(traceback.format_exc(), file=sys.stderr)
            exit(1)

        if args.tac:
            exit(0)

        """
        xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
        OPTIMIZER
        xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
        """
        if (args.optimize == 0) and (
            args.fold_constants or args.eliminate_unreachable_code or \
            args.propagate_copies or args.eliminate_dead_stores):
            # For the case when only the flags are used, but not the -O flag.
            iterationSteps = optimizer.MAX_ITERATION_STEPS
        else:
            iterationSteps = args.optimize

        optimizationFlags = optimizer.TACOptimizationFlags(
            constant_folding                = args.fold_constants               or bool(args.optimize),
            unreachable_code_elimination    = args.eliminate_unreachable_code   or bool(args.optimize),
            copy_propagation                = args.propagate_copies             or bool(args.optimize),
            dead_store_elimination          = args.eliminate_dead_stores        or bool(args.optimize),
            iteration_steps                 = iterationSteps
        )

        try:
            tacOptimizer = optimizer.TACOptimizer(optimizationFlags)
            # Modifies the inner instructions of the program.
            tacOptimizer.optimize(tacProgram)
        except Exception as e:
            print(f"Optimizer exception:\n{e}", file=sys.stderr)
            if args.verbose:
                print(traceback.format_exc(), file=sys.stderr)
            exit(1)

        if args.verbose:
            print(f"TAC:\n{tacProgram}")

        """
        xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
        ASSEMBLY GENERATION
        xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
        """
        try:
            match arch:
                case TargetArchitectures.x64:
                    assemblyProgram = assembler_x64.AssemblerProgram(tacProgram)
                case TargetArchitectures.calci32:
                    assemblyProgram = assembler_calci32.AssemblerProgram(tacProgram)
                case _:
                    raise ValueError("Invalid architecture")

            if args.verbose >= 2:
                print(f"Assembly stage:\n{assemblyProgram.print()}")

        except Exception as e:
            print(f"Assembler exception:\n{e}", file=sys.stderr)
            if args.verbose:
                print(traceback.format_exc(), file=sys.stderr)
            exit(1)

        if args.codegen:
            exit(0)

        assemblyCode = assemblyProgram.emitCode()
        if args.verbose:
            print(f"Assembly code:\n{assemblyCode}")

        if assemblyFile:
            with open(assemblyFile, "w") as f:
                f.write(assemblyCode)
        else:
            print("No assembly file will be generated, use the -o flag")

        if args.generate_assembly:
            exit(0)

    """
    xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
    ASSEMBLER AND LINKER
    xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
    """
    exeOutput: str
    if args.output is None:
        if args.generate_object:
            exeOutput = f"{inputFileBasename}.o"
        else:
            exeOutput = inputFileBasename
    else:
        exeOutput = args.output

    assemblerCommand: list[str] = [globalContext.linkerRoute, assemblyFile, "-o", exeOutput]

    if not args.nostdlib and globalContext.useCalcicSTDLibraries:
        # Include the calcic standard libraries.
        libBuildObject: str = str(libPath / f"build/{arch.name.lower()}/calcic_libc.o")
        if not os.path.exists(libBuildObject):
            print(f"Libraries missing: {libBuildObject}. Please, build the calcic libraries.", file=sys.stderr)
            exit(1)

        assemblerCommand.insert(1, libBuildObject)

    if args.generate_object:
        assemblerCommand.append("-c")
    if args.layout:
        assemblerCommand += ["-T", args.layout]
    if args.library:
        for lib in args.library:
            assemblerCommand.append("-l")
            assemblerCommand.append(lib)
            
    if not globalContext.useGCCLibraries:
        if arch == TargetArchitectures.x64:
            # Tell ldd not to use the built in functions and the GCC standard libraries, use CALCIC's instead.
            assemblerCommand.extend(("-nostdlib", "-fno-builtin"))

        # When generating an object (.o), do not add the entry point. Only do it when generating an 
        # executable. Do not add it when the --nostartfiles argument is passed.
        if not args.generate_object and not args.nostartfiles:
            entryPointPath: str = str(libPath / f"build/{arch.name.lower()}/program_entry.o")
            assemblerCommand.insert(1, entryPointPath)

    if args.verbose > 0 and arch == TargetArchitectures.calci32:
        # Pass verbosity level to calcil.
        assemblerCommand.append("-" + "v" * args.verbose)

    if args.verbose:
        cmd = ' '.join(assemblerCommand)
        print(f"Running assembler: {cmd}")
    
    assemblyStatus = subprocess.run(assemblerCommand)
    retCode = assemblyStatus.returncode
    if retCode != 0:
        exit(retCode)

    # Do not remove the assembly file if it's been the input of the program.
    if not isInputAssemblyFile:
        os.remove(assemblyFile)
    