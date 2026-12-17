import React from 'react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';

interface FullReportProps {
  markdown: string;
}

export const FullReport: React.FC<FullReportProps> = ({ markdown }) => {
  if (!markdown.trim()) {
    return <p className="rounded-xl bg-slate-50 p-6 text-sm text-slate-500">No full report is available for this analysis.</p>;
  }

  const parts = markdown.split(/(?=^##\s+)/m);
  const intro = parts[0];
  const sections = parts.slice(1).map((content, index) => ({
    content,
    title: content.match(/^##\s+(.+)$/m)?.[1] || `Section ${index + 1}`,
    id: `report-section-${index}`,
  }));

  const components: React.ComponentProps<typeof ReactMarkdown>['components'] = {
    h1: ({ children }) => <h3 className="text-2xl font-bold tracking-tight text-slate-900 sm:text-3xl">{children}</h3>,
    h2: ({ children }) => <h3 className="mb-4 text-xl font-bold tracking-tight text-slate-900">{children}</h3>,
    h3: ({ children }) => <h4 className="mt-6 mb-3 text-base font-bold text-slate-800">{children}</h4>,
    p: ({ children }) => <p className="my-3 leading-7 text-slate-700">{children}</p>,
    ul: ({ children }) => <ul className="my-4 list-disc space-y-2 pl-6 leading-7 text-slate-700">{children}</ul>,
    ol: ({ children }) => <ol className="my-4 list-decimal space-y-2 pl-6 leading-7 text-slate-700">{children}</ol>,
    a: ({ href, children }) => <a href={href} target="_blank" rel="noreferrer" className="break-words text-blue-700 underline">{children}</a>,
    table: ({ children }) => <div className="my-5 overflow-x-auto rounded-lg border border-slate-200"><table className="w-full min-w-[360px] text-left text-sm">{children}</table></div>,
    th: ({ children }) => <th className="bg-slate-50 px-4 py-3 font-semibold text-slate-800">{children}</th>,
    td: ({ children }) => <td className="border-t border-slate-100 px-4 py-3 align-top text-slate-700">{children}</td>,
    blockquote: ({ children }) => <blockquote className="my-4 border-l-4 border-blue-200 bg-blue-50 px-4 py-1">{children}</blockquote>,
    hr: () => null,
  };

  return (
    <div className="grid gap-8 lg:grid-cols-[210px_minmax(0,1fr)]">
      {sections.length > 0 && <nav aria-label="Report sections" className="lg:sticky lg:top-6 lg:self-start">
        <p className="mb-3 text-xs font-bold uppercase tracking-wider text-slate-400">In this report</p>
        <div className="flex gap-2 overflow-x-auto pb-2 lg:flex-col lg:overflow-visible">
          {sections.map((section, index) => <a key={section.id} href={`#${section.id}`} className="shrink-0 rounded-lg px-3 py-2 text-sm text-slate-600 hover:bg-blue-50 hover:text-blue-700"><span className="mr-2 text-xs text-slate-400">{String(index + 1).padStart(2, '0')}</span>{section.title}</a>)}
        </div>
      </nav>}
      <article className="min-w-0 text-sm sm:text-base">
        <header className="border-b border-slate-200 pb-6"><ReactMarkdown remarkPlugins={[remarkGfm]} components={components}>{intro}</ReactMarkdown></header>
        {sections.map((section) => <section key={section.id} id={section.id} className="scroll-mt-6 border-b border-slate-100 py-7 last:border-0"><ReactMarkdown remarkPlugins={[remarkGfm]} components={components}>{section.content}</ReactMarkdown></section>)}
      </article>
    </div>
  );
};
