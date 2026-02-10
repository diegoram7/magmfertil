import nbformat
from nbconvert.preprocessors import ExecutePreprocessor
import os

notebook_path = 'c:/Users/diego/Projects/Magmfertil/notebooks/02_Feature_Comparison_CLR.ipynb'

print(f"Executing notebook: {notebook_path}")

try:
    with open(notebook_path, 'r', encoding='utf-8') as f:
        nb = nbformat.read(f, as_version=4)

    ep = ExecutePreprocessor(timeout=600, kernel_name='python3')
    
    # Run from the notebooks directory
    ep.preprocess(nb, {'metadata': {'path': 'c:/Users/diego/Projects/Magmfertil/notebooks'}})

    # Optional: Save the executed notebook
    # with open(notebook_path, 'w', encoding='utf-8') as f:
    #     nbformat.write(nb, f)

    print("Notebook executed successfully.")
    
    # Find the output cell for the comparative summary
    # It's usually near the end
    for cell in reversed(nb.cells):
        if cell.cell_type == 'code' and cell.outputs:
            for output in cell.outputs:
                if output.output_type == 'stream' and 'AUC' in output.text:
                    print("\nFinal Summary Table:")
                    print(output.text)
                    break
            else:
                continue
            break

except Exception as e:
    print(f"Error executing notebook: {e}")
    # Print more details if it's a CellExecutionError
    if "CellExecutionError" in str(type(e)):
        print(e)
