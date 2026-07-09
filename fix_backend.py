files = ['src/02_eda.py', 'src/05_evaluate.py', 'src/06_predict.py']
search_text = 'import matplotlib.pyplot as plt'
insert_lines = 'import matplotlib\nmatplotlib.use("Agg")  # Non-interactive backend for saving files\n'

for filepath in files:
    with open(filepath, 'r', encoding='ascii') as f:
        content = f.read()
    if 'matplotlib.use("Agg")' not in content:
        content = content.replace(search_text, insert_lines + search_text, 1)
        with open(filepath, 'w', encoding='ascii') as f:
            f.write(content)
        print('Fixed: ' + filepath)
    else:
        print('Already fixed: ' + filepath)
print('Done!')
