# Project ideas

Ideas for your first project of your own, all with data you are allowed to use. You know the first six from the
video. We checked the conditions on 21 December 2026. They can change: read them yourself before you start. This is
no legal advice.

Protected data, such as manufacturers' manuals, books or your company's documents, you use only for yourself. Show
them and pass them on only with permission.

## How to start
- Narrow it down: one topic, one collection of documents. Better a small assistant that measures well than a large
  one that wants everything.
- The test set first: question, the place that answers it and the answer, plus questions without an answer in the
  documents. Best of all, someone who knows the subject checks whether the answers are right.
- Measure the search first (3.2), then the answers. What the search does not find, the model cannot answer.
- Graph and agent only in your second project, once you know what your simple setup cannot do (7.5, 8.3, 10.1).

## 1. Answers on a law
- **Data:** the laws and regulations of the United Kingdom, also as XML, https://www.legislation.gov.uk/ (each item
  has its data at its address plus `/data.xml`). That is how the laws in 4.9 came into the course.
- **Conditions:** the content is under the Open Government Licence v3.0, except where otherwise stated; name the
  source. The revised versions on the site can lack changes that are not yet applied: each one says so in its
  "Changes to legislation" message.
- **Setup:** one chunk per regulation or section, with a provenance line (law › regulation); hybrid search, because
  people ask for regulation numbers (4.3).
- **Test set:** 40 questions with the right regulation, plus 10 that the law does not answer.

## 2. A regulation of the EU
- **Data:** the legal texts of the EU, https://eur-lex.europa.eu/, for example the General Data Protection
  Regulation: https://eur-lex.europa.eu/eli/reg/2016/679/oj
- **Conditions:** unless stated otherwise, the legal documents may be reused, also commercially (Commission
  Decision 2011/833/EU). Summaries and consolidated texts are under CC BY 4.0: name the source and say what you
  changed. The terms: https://eur-lex.europa.eu/content/legal-notice/legal-notice.html
- **Setup:** articles and recitals, the reasons in front of the articles, as chunks of their own; the number of the
  article in the provenance line.
- **Test set:** questions with the right article, and questions that go through cross-references (article A refers
  to article B).

## 3. The documentation of an open-source tool
- **Data:** the documentation of a tool you use yourself, usually in the tool's repository.
- **Conditions:** usually an open licence, for example CC BY 4.0 for the text. It is in the file `LICENSE` or at the
  foot of the documentation; text and code sometimes have different ones.
- **Setup:** structure chunking by headings, hybrid search for function names, the version as a field in the index
  and a filter on it, like the permissions in 5.2.
- **Test set:** questions with exact names, per version, because the same question has a different answer in each
  version.

## 4. Your own notes
- **Data:** your notes, lecture notes, recipes, whatever you collect.
- **Conditions:** the rights are yours. With a local model nothing leaves your computer (1.4).
- **Setup:** RAG with an index; with few notes perhaps everything in the prompt (10.1), measured on the test set.
- **Test set:** 30 questions whose answers you know. They are quickly written.

## 5. A club
- **Data:** the club's help page (in 10.1 it still fitted into the prompt), plus the minutes of its meetings.
- **Conditions:** the rights belong to the club. Minutes contain names and other personal data: clarify beforehand
  who may see them and whether they may go into an assistant at all.
- **Setup:** roles as in 5.2 (members see the help page, the committee the minutes as well), privacy in the trace
  and in the cache as in 6.6.
- **Test set:** real questions from members, plus a permissions test as in 5.2: questions that a role must not get
  an answer to.

## 6. Open statistics
- **Data:** open public data from the United Kingdom, collected at https://www.data.gov.uk/ (tables from
  government departments, local councils and other public bodies).
- **Conditions:** the licence is given per dataset, often the Open Government Licence v3.0, which asks you to name
  the source: https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/
- **Setup:** tables in SQLite, queries with SQL, read only, as in 8.2.
- **Test set:** questions with a number as the expected value, computed with your own query.

## 7. Business in Parliament
- **Data:** debates and bills of the UK Parliament, https://hansard.parliament.uk/ and the interfaces at
  https://developer.parliament.uk/
- **Conditions:** much of it is under the Open Parliament Licence: reuse is allowed with an attribution statement
  and, where possible, a link to the licence. Personal data, the Royal Arms and the Crowned Portcullis and the rights
  of third parties are excluded. The terms:
  https://www.parliament.uk/site-information/copyright-parliament/open-parliament-licence/
- **Setup:** an index with fields for the session, the kind and the date, and a filter on them.
- **Test set:** questions with the right debate or bill.

## 8. The Python documentation
- **Data:** the documentation of Python for download: https://docs.python.org/3/download.html
- **Conditions:** the text under the Python Software Foundation License Version 2, the code examples in addition
  under the Zero-Clause BSD licence, a free licence without conditions; both are on
  https://docs.python.org/3/license.html
- **Setup:** structure chunking by headings, hybrid search for names such as `str.removeprefix`.
- **Test set:** 50 questions, many with exact identifiers.

## 9. Food
- **Data:** an open database of ingredients and nutritional values: https://world.openfoodfacts.org/data
- **Conditions:** the database under the Open Database License (ODbL): name the source, share changes to the
  database under the same licence. The product images are under CC BY-SA.
- **Setup:** tables with SQL for nutritional values, text for lists of ingredients, a router as in 8.2.
- **Test set:** filter questions such as "Which cereals have less than 10 g of sugar?", with the expected value from
  your query.

## 10. A topic graph
- **Data:** facts with their relations from https://www.wikidata.org/, plus the articles from
  https://en.wikipedia.org/
- **Conditions:** the facts in the public domain (CC0), the articles under CC BY-SA 4.0: name the source, pass them
  on under the same licence.
- **Setup:** graph plus text. In 8.3 the graph was not worth it for our handbook; here you have data with many
  relations to measure it anew. A second project.
- **Test set:** questions over two steps, such as "In which country is the birthplace of …?".

## 11. Your own code repository
- **Data:** the code of a project you are working on.
- **Conditions:** you may use your own code. Your company's code only with permission, and with a model in the
  cloud: clarify beforehand what leaves your computer.
- **Setup:** hybrid search for the names of functions and classes; or a search at runtime, like an agent with grep
  (7.5, 10.1).
- **Test set:** questions such as "Where is X set?" and "Who calls Y?", with file and line as the evidence.
