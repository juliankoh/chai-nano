import { useState } from 'react'
import { Button } from '@/components/ui/button'
import { Textarea } from '@/components/ui/textarea'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { embed, embeddingDim } from '@/lib/esm'

const DEFAULT_SEQUENCE = 'MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG'

export function Embeddings() {
  const [sequence, setSequence] = useState(DEFAULT_SEQUENCE)
  const [result, setResult] = useState<{
    embeddings: Float32Array
    dim: number
    rows: number
    time: number
  } | null>(null)
  const [error, setError] = useState<string | null>(null)

  const handleGenerate = () => {
    const seq = sequence.trim().toUpperCase()
    if (!seq) {
      setError('Please enter a sequence')
      return
    }

    setError(null)
    try {
      const start = performance.now()
      const embeddings = embed(seq)
      const elapsed = performance.now() - start

      const dim = embeddingDim()
      const rows = embeddings.length / dim

      setResult({ embeddings, dim, rows, time: elapsed })
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Generation failed')
    }
  }

  const formatPreview = () => {
    if (!result) return ''

    const { embeddings, dim, rows } = result
    const arr = Array.from(embeddings)
    const preview = []

    for (let i = 0; i < Math.min(3, rows); i++) {
      const row = arr.slice(i * dim, i * dim + 5).map((v) => v.toFixed(4))
      preview.push(`  [${row.join(', ')}, ...]`)
    }
    if (rows > 3) preview.push('  ...')

    return `Shape: [${rows}, ${dim}]\n[\n${preview.join(',\n')}\n]`
  }

  return (
    <div className="space-y-6">
      <Card>
        <CardHeader>
          <CardTitle>Amino Acid Sequence</CardTitle>
          <CardDescription>
            Enter a protein sequence to generate ESM-2 embeddings.
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-4">
          <Textarea
            value={sequence}
            onChange={(e) => setSequence(e.target.value)}
            placeholder="MQIFVKTLTGK..."
            className="font-mono min-h-[100px]"
          />
          <Button onClick={handleGenerate}>Generate Embeddings</Button>
          {error && <p className="text-sm text-destructive">{error}</p>}
        </CardContent>
      </Card>

      {result && (
        <Card>
          <CardHeader>
            <CardTitle>Embeddings</CardTitle>
            <CardDescription>
              Shape: [{result.rows}, {result.dim}] • {result.time.toFixed(1)}ms
            </CardDescription>
          </CardHeader>
          <CardContent>
            <div className="grid grid-cols-3 gap-4 mb-4">
              <div className="text-center">
                <div className="text-2xl font-bold text-primary">{sequence.trim().length}</div>
                <div className="text-xs text-muted-foreground">Residues</div>
              </div>
              <div className="text-center">
                <div className="text-2xl font-bold text-primary">{result.dim}</div>
                <div className="text-xs text-muted-foreground">Embedding Dim</div>
              </div>
              <div className="text-center">
                <div className="text-2xl font-bold text-primary">{result.time.toFixed(1)}</div>
                <div className="text-xs text-muted-foreground">Time (ms)</div>
              </div>
            </div>
            <pre className="bg-secondary/50 p-4 rounded-lg overflow-auto max-h-[200px] text-sm font-mono">
              {formatPreview()}
            </pre>
          </CardContent>
        </Card>
      )}
    </div>
  )
}
