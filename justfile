import '.justfiles/build.just'
import '.justfiles/lint.just'
mod test '.justfiles/test.just'

# List the recipes.
default:
    @just --list --list-submodules
