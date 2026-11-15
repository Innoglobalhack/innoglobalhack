export function parseCSV(text: string): string[][] {
  const result: string[][] = [];
  let row: string[] = [];
  let field = '';
  let inQuotes = false;

  for (let i = 0; i < text.length; i++) {
    const char = text[i];
    const nextChar = text[i + 1];

    if (inQuotes) {
      if (char === '"' && nextChar === '"') {
        field += '"';
        i++;
      } else if (char === '"') {
        inQuotes = false;
      } else {
        field += char;
      }
    } else {
      if (char === '"') {
        inQuotes = true;
      } else if (char === ',') {
        row.push(field);
        field = '';
      } else if (char === '\n' || (char === '\r' && nextChar === '\n')) {
        if (char === '\r') i++;
        row.push(field);
        if (row.length > 1 || row[0] !== '') result.push(row);
        row = [];
        field = '';
      } else {
        field += char;
      }
    }
  }

  if (field || row.length > 0) {
    row.push(field);
    if (row.length > 1 || row[0] !== '') result.push(row);
  }

  return result;
}
