import React from 'react';
import { FileSearch, FolderLock, Hammer, Sparkles } from 'lucide-react';

export const DocumentsPage: React.FC = () => (
  <div className="space-y-8">
    <div className="rounded-2xl border border-slate-800 bg-gradient-to-br from-slate-900 to-blue-950 p-6 text-white shadow-sm sm:p-8">
      <div className="flex items-center gap-2 text-blue-300">
        <FolderLock className="h-5 w-5" />
        <span className="text-xs font-bold uppercase tracking-wider">Research Vault</span>
      </div>
      <h1 className="mt-2 text-2xl font-black tracking-tight sm:text-3xl">Your research library</h1>
      <p className="mt-2 max-w-2xl text-sm leading-relaxed text-slate-200">
        A dedicated space for the documents that support your investment research.
      </p>
    </div>

    <div className="rounded-2xl border border-slate-200 bg-white px-6 py-12 text-center shadow-sm sm:px-10 sm:py-16">
      <div className="mx-auto flex h-16 w-16 items-center justify-center rounded-2xl border border-blue-100 bg-blue-50 text-blue-600">
        <Hammer className="h-8 w-8" />
      </div>
      <span className="mt-6 inline-flex rounded-full border border-amber-200 bg-amber-50 px-3 py-1 text-xs font-semibold text-amber-700">
        In development
      </span>
      <h2 className="mt-4 text-2xl font-bold tracking-tight text-slate-900">Research Vault is being built</h2>
      <p className="mx-auto mt-3 max-w-xl text-base leading-7 text-slate-600">
        We’re working on a place to organize research documents and connect them to your analysis. Document upload and research retrieval are not available here yet.
      </p>
      <div className="mx-auto mt-8 grid max-w-2xl gap-4 text-left sm:grid-cols-2">
        <div className="rounded-xl border border-slate-200 bg-slate-50 p-5">
          <FileSearch className="h-5 w-5 text-blue-600" />
          <h3 className="mt-3 text-sm font-bold text-slate-900">Organize your research</h3>
          <p className="mt-1 text-sm leading-6 text-slate-600">A planned home for company filings, transcripts and other research documents.</p>
        </div>
        <div className="rounded-xl border border-slate-200 bg-slate-50 p-5">
          <Sparkles className="h-5 w-5 text-blue-600" />
          <h3 className="mt-3 text-sm font-bold text-slate-900">Document-supported analysis</h3>
          <p className="mt-1 text-sm leading-6 text-slate-600">We’re working toward using relevant documents to support future research.</p>
        </div>
      </div>
    </div>
  </div>
);
