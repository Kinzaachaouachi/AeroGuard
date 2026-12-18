import React from 'react';
import { AlertTriangle } from 'lucide-react';

export default function ErrorMessage({ text }) {
  return <div className="error-banner" role="alert"><AlertTriangle size={16}/><span>{text}</span></div>;
}
