# **************************************************************************************************
# Use it to build the calcic Standard Libraries.
# Written by dabecart, 2026.
# 
# Call it with "make" to build (defaults to ARCH=x64), "make ARCH=calci32" for calci32,
# or use "make clean" to clean the temporary built files.
# **************************************************************************************************

# Default architecture if none is specified.
ARCH ?= x64

# Variables.
CC       		:= ../calcic
LD_x64      	:= ld
LD_calci32  	:= ../linker/calcil/calcil
CFLAGS   		:= -O --nostdlib	# Enable optimizations, do not use the previously compiled libraries.
LDFLAGS_x64 	:= -r				# Relocatable flag to join objects without making a binary.
LDFLAGS_calci32 := -c				# Create an object file.

# Enable float/double support for the x64 architecture.
CFLAGS_x64		:= -DARCH_SUPPORTS_FLOAT

# Output names
ENTRY_OBJ 	:= program_entry.o
LIB_OBJ 	:= calcic_libc.o
SRC_DIR    	:= src
BUILD_DIR 	:= build/$(ARCH)

PROGRAM_ENTRY_SRC := $(SRC_DIR)/arch/$(ARCH)/program_entry.s

# Find .c files in src/, including src/arch/$(ARCH)/ but excluding other arch folders.
SRCS := $(shell find $(SRC_DIR) \( -name "*.c" -o -name "*.s" \) \( -path "$(SRC_DIR)/arch/$(ARCH)/*" -o ! -path "$(SRC_DIR)/arch/*" \))
# Do not include the program entry in the compiled libraries.
SRCS := $(filter-out $(PROGRAM_ENTRY_SRC),$(SRCS))

# Map .c and .s files to .o files in a separate build directory.
REL_SRCS := $(SRCS:$(SRC_DIR)/%=%)
OBJS     := $(patsubst %.c,$(BUILD_DIR)/%.o,$(patsubst %.s,$(BUILD_DIR)/%.o,$(REL_SRCS)))

# Default rule.
all: $(BUILD_DIR)/$(LIB_OBJ) $(BUILD_DIR)/$(ENTRY_OBJ)

# Rule to create the entry object file.
$(BUILD_DIR)/$(ENTRY_OBJ) : $(PROGRAM_ENTRY_SRC)
	@echo "Creating program entry object file"
	@mkdir -p $(dir $@)
	@$(CC) $(CFLAGS) -m $(ARCH) -c $(PROGRAM_ENTRY_SRC) -o $@

# Rule to link all individual objects into one single object file.
$(BUILD_DIR)/$(LIB_OBJ): $(OBJS)
	@echo "Linking all objects into $@"
	@$(LD_$(ARCH)) $(LDFLAGS_$(ARCH)) $(OBJS) -o $@

# Rule to compile .c files to .o files.
# This pattern handles the subdirectories (stdlib, string, etc.)
$(BUILD_DIR)/%.o: $(SRC_DIR)/%.c
	@mkdir -p $(dir $@)
	@echo "Compiling $<"
	@$(CC) $(CFLAGS) $(CFLAGS_$(ARCH)) -m $(ARCH) -c $< -o $@
ifeq ($(ARCH),x64)
# Convert .globl -> .weak
	@objcopy --weaken $@
endif

# Rule to compile .s files to .o files.
$(BUILD_DIR)/%.o: $(SRC_DIR)/%.s
	@mkdir -p $(dir $@)
	@echo "Compiling $<"
	@$(CC) $(CFLAGS) -m $(ARCH) -c $< -o $@
ifeq ($(ARCH),x64)
# Convert .globl -> .weak.
	@objcopy --weaken $@
endif

# Clean up.
clean:
	@rm -rf build

.PHONY: all clean