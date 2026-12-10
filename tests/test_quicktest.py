"""Which tests a change can reach (``tools/quicktest.py``): read from the imports, nothing is run."""
from tools import quicktest


def chosen(*files: str) -> set[str]:
    return set(quicktest.choose(list(files)))


def test_a_change_of_the_window_asks_for_the_tests_of_the_window_not_for_all():
    got = chosen("handwriter/gui.py")
    assert {"tests/test_gui.py", "tests/test_gui_library.py"} <= got
    assert not got & {"tests/test_layout.py", "tests/test_words.py", "tests/test_wordseams.py", "tests/test_rows.py",
                      "tests/test_mathparse.py", "tests/test_page.py"}


def test_a_change_deep_down_asks_for_everything_that_stands_on_it():
    got = chosen("handwriter/layout.py")
    assert {"tests/test_layout.py", "tests/test_words.py", "tests/test_gui.py", "tests/test_slips.py"} <= got
    assert "tests/test_mathparse.py" not in got  # (the parser of formulas knows nothing of the layout)


def test_a_changed_test_asks_for_itself_and_a_helper_for_the_tests_that_use_it():
    assert chosen("tests/test_rows.py") == {"tests/test_rows.py"}
    got = chosen("tests/inkpage.py")
    assert {"tests/test_fixing.py", "tests/test_making.py", "tests/test_gui_library.py"} <= got
    assert "tests/test_layout.py" not in got


def test_a_file_that_is_no_module_asks_for_the_tests_that_name_it():
    assert "tests/test_document.py" in chosen("FORMAT.md")
    assert "tests/test_template.py" in chosen("template/manifest.txt")
    assert "tests/test_repo.py" in chosen("README.md")  # (it reads every text file of the repository)


def test_an_import_inside_a_function_counts():
    known = quicktest.sources()
    assert "handwriter.gui" in quicktest.imports_of(known["handwriter.gui_library"], "handwriter.gui_library", known)
    assert "handwriter.rows" in quicktest.imports_of(known["handwriter.harvest"], "handwriter.harvest", known)


def test_a_change_of_the_tool_itself_asks_for_every_test():
    every = {"tests/" + p.name for p in (quicktest.ROOT / "tests").glob("test_*.py")}
    assert chosen("tools/quicktest.py") == every
