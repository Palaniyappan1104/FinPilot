import { marked, type Token, type Tokens } from 'marked';
import type { Content, ContentText, TDocumentDefinitions } from 'pdfmake/interfaces';

const inline = (tokens: Token[] = []): ContentText[] => tokens.map((token): ContentText => {
  switch (token.type) {
    case 'strong': return { text: inline(token.tokens), bold: true };
    case 'em': return { text: inline(token.tokens), italics: true };
    case 'link': return { text: inline(token.tokens), link: token.href, color: '#1d4ed8', decoration: 'underline' };
    case 'codespan': return { text: token.text, color: '#1e40af' };
    case 'br': return { text: '\n' };
    case 'text': return { text: token.text };
    case 'escape': return { text: token.text };
    default: return { text: 'text' in token ? String(token.text) : token.raw };
  }
});

const blocks = (tokens: Token[]): Content[] => tokens.flatMap((token): Content[] => {
  switch (token.type) {
    case 'heading': return [{ text: inline(token.tokens), style: token.depth === 1 ? 'title' : token.depth === 2 ? 'section' : 'subheading', headlineLevel: token.depth }];
    case 'paragraph': return [{ text: inline(token.tokens), style: 'paragraph' }];
    case 'text': return [{ text: token.tokens ? inline(token.tokens) : token.text, style: 'paragraph' }];
    case 'list': {
      const list = token as Tokens.List;
      const items = list.items.map((item) => ({ stack: blocks(item.tokens) }));
      return [list.ordered ? { ol: items, start: typeof list.start === 'number' ? list.start : 1, margin: [12, 0, 0, 10] } : { ul: items, margin: [12, 0, 0, 10] }];
    }
    case 'table': {
      const table = token as Tokens.Table;
      const row = (cells: Tokens.TableCell[], header: boolean) => cells.map((cell) => ({ text: inline(cell.tokens), bold: header, margin: [4, 5, 4, 5] as [number, number, number, number], fillColor: header ? '#eff6ff' : undefined }));
      return [{ table: { headerRows: 1, widths: table.header.map(() => '*'), body: [row(table.header, true), ...table.rows.map((cells) => row(cells, false))] }, layout: 'lightHorizontalLines', margin: [0, 4, 0, 14] }];
    }
    case 'blockquote': return [{ stack: blocks(token.tokens || []), margin: [12, 3, 0, 8], color: '#475569' }];
    case 'code': return [{ text: token.text, fontSize: 9, margin: [0, 5, 0, 10] }];
    case 'hr': case 'space': return [];
    default: return [{ text: token.raw, style: 'paragraph' }];
  }
});

export async function downloadReportPdf(markdown: string, ticker: string): Promise<void> {
  if (!markdown.trim()) throw new Error('This report has no content to export.');
  const [{ default: pdfMake }, fonts] = await Promise.all([
    import('pdfmake/build/pdfmake'),
    import('pdfmake/build/vfs_fonts'),
  ]);
  pdfMake.vfs = fonts.default;
  const definition: TDocumentDefinitions = {
    info: { title: `FinPilot Research Report - ${ticker}` },
    pageSize: 'A4',
    pageMargins: [50, 55, 50, 55],
    footer: (page, count) => ({ text: `FinPilot Research Report   •   ${page} / ${count}`, alignment: 'right', color: '#64748b', fontSize: 9, margin: [50, 15, 50, 0] }),
    content: blocks(marked.lexer(markdown)),
    defaultStyle: { font: 'Roboto', fontSize: 10.5, color: '#334155', lineHeight: 1.35 },
    styles: {
      title: { fontSize: 22, bold: true, color: '#0f172a', margin: [0, 0, 0, 16] },
      section: { fontSize: 15, bold: true, color: '#1e3a8a', margin: [0, 18, 0, 8] },
      subheading: { fontSize: 12, bold: true, color: '#1e293b', margin: [0, 12, 0, 6] },
      paragraph: { margin: [0, 0, 0, 10] },
    },
    pageBreakBefore: (current, following) => Boolean(current.headlineLevel && following.length === 0),
  };
  const safeTicker = ticker.replace(/[^a-zA-Z0-9._-]/g, '_') || 'report';
  await new Promise<void>((resolve, reject) => {
    try { pdfMake.createPdf(definition).download(`finpilot_${safeTicker}_report.pdf`, resolve); }
    catch (error) { reject(error); }
  });
}
