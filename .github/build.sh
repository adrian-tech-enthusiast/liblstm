#!/bin/bash
#
# @file build.sh
# @brief Script to build the main application and create libraries.
#
# This script sets up the environment and builds the main application executable
# and the associated shared and static libraries. It uses helper functions defined
# in helper.sh for various build-related tasks.
#
# @usage
# Run this script from the root of your project:
#   ./build.sh;
#
# Global settings:
# - BASE_NAME: Base name for the project.
# - PROJECT_PATH: Root path of the project.
# - TEST_DEPENDENCIES: Dependencies for tests.
# - LIBRARY_DEPENDENCIES: Dependencies for libraries.
# - LIBRARY_CODE_SEARCH_PATHS: Search paths for library code.
# - TEST_CODE_SEARCH_PATHS: Search paths for test code.
# - BASE_BUILD_PATH: Base build directory.
# - LIBRARY_BUILD_PATH: Build directory for libraries.
# - TEST_BUILD_PATH: Build directory for tests.
# - BIN_PATH: Output directory for binaries.
# - APP_NAME: Name of the main application.

# Determine the directory of the script
SCRIPT_DIR=$(dirname "$(readlink -f "$0")");
# Load helper functions
source "$SCRIPT_DIR/helper.sh";

# Global Settings.
BASE_NAME='liblstm';   # Base name for the project.
PROJECT_PATH=$(pwd);   # Root path of the project.

# Dependencies for tests and library (add as needed).
CUSTOM_DEPENDENCIES='-lactivation -lmatrixmath -lmatrixmath_serializer -lfile -lstr -ljson -ldataset';
TEST_DEPENDENCIES="-lm $CUSTOM_DEPENDENCIES";
LIBRARY_DEPENDENCIES="-lm $CUSTOM_DEPENDENCIES";

# Search paths for library and test code.
LIBRARY_CODE_SEARCH_PATHS="$PROJECT_PATH/include $PROJECT_PATH/src";
TEST_CODE_SEARCH_PATHS="$LIBRARY_CODE_SEARCH_PATHS $PROJECT_PATH/tests";

# Build paths.
BASE_BUILD_PATH="$PROJECT_PATH/build";
LIBRARY_BUILD_PATH="$BASE_BUILD_PATH/library";
TEST_BUILD_PATH="$BASE_BUILD_PATH/test";

# Output paths.
BIN_PATH="$PROJECT_PATH/bin";
APP_NAME="$BASE_NAME.app";

# Ensure that required library dependencies are installed on the local system
missing_libs=()  # Initialize an empty array to track missing libraries

# Extract the library names from LIBRARY_DEPENDENCIES
for dep in $CUSTOM_DEPENDENCIES; do
  if [[ $dep == -l* ]]; then
    lib_name="lib${dep:2}.so"  # Remove the '-l' prefix and append '.so' to get the library filename
    lib_path="/usr/local/lib/$lib_name"  # Construct the full path to the library
    if [ ! -f "$lib_path" ]; then  # If the library file is not found
      missing_libs+=("$lib_name")  # Add the missing library to the list
    fi
  fi
done
# If there are any missing libraries, attempt to install them
if [ ${#missing_libs[@]} -gt 0 ]; then
  echo "Missing libraries detected: ${missing_libs[*]}"
  echo "Attempting to install the missing dependencies..."
  sudo "$SCRIPT_DIR/install_from_remote.sh"  # Run the installation script with sudo
fi

# Clean up build directory before start the build.
clean_directory "$BASE_BUILD_PATH";

# Build the main app.
app_files_to_compile=$(get_files_to_compile "$TEST_CODE_SEARCH_PATHS");
build_app "$app_files_to_compile" $TEST_BUILD_PATH $APP_NAME "$TEST_DEPENDENCIES" $BIN_PATH;

# Create shared and static libraries.
library_files_to_compile=$(get_files_to_compile "$LIBRARY_CODE_SEARCH_PATHS");
create_libraries "$library_files_to_compile" $LIBRARY_BUILD_PATH $BASE_NAME "$LIBRARY_DEPENDENCIES" $BIN_PATH;

# Clean precompiled header files from the project directories.
clean_project_precompiled_headers "$PROJECT_PATH" > /dev/null;

# Test the APP execution.
"$BIN_PATH/$APP_NAME";
