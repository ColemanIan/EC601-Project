CAGE, phases 2 to 7 (bundle of November 24)
===========================================

This bundle is the whole repository tree as of the plan's phases 2 to 7: the data-phase files (some changed) and
every new file. To apply it, unzip it over the repository root and let git show what changed:

    cd /projectnb/ece601/colemian/EC601        # or the laptop clone
    unzip -o cage_v2_phases_2_7.zip
    git status                                 # new and modified files
    git diff --stat                            # how much each existing file changed

Then follow the plan document, tab "2-7 · Overview and workflow", section "Before the first stage".

What was and was not run before this bundle was made is listed in the same tab and on the Code Reference page.
In short: every numpy function and every stage file is covered by tests that were run (431 pass); the PyTorch code
was written without PyTorch available, so its tests have not been run with real PyTorch. Run `pytest` first.
