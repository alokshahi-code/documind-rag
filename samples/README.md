# Sample knowledge base

Three fictional documents are included so you can exercise the pipeline without
hunting for PDFs:

| File | Suggested questions |
| --- | --- |
| `employee_handbook.txt` | How much paid parental leave is offered? What is the home office stipend? Can unused vacation be carried over? |
| `customer_support_policy.txt` | What is the return window? How much does expedited shipping cost? How long is the mattress sleep trial? |
| `product_specifications.txt` | What is the Aurora X1 screen resolution? How much RAM does it have? What does the warranty cover? |

## PDF versions

Run the generator to create paginated PDF copies in `samples/pdf/`:

```powershell
python samples/generate_samples.py
```

The PDFs include a page footer, which makes it easy to verify that citations
report the correct page numbers.

## Good tests of grounding

- Ask a question that is answered in one document only.
- Ask a question the documents do not answer. The assistant must respond with
  exactly:

  > I could not find sufficient information in the uploaded documents to answer this question.

- Select a single document in the UI's **Focus documents** control and ask a
  question that is answered only by a different document. The answer should be
  the insufficient-information response, because retrieval is scoped to the
  selected document.
- Ask about a conflicting or missing detail (for example, a warranty length that
  is not stated) and confirm the model does not invent a value.
