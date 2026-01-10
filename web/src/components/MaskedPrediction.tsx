import { useState } from 'react'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { predictMasked, type Prediction } from '@/lib/esm'

const DEFAULT_SEQUENCE = 'MQIF*KTLTGKTITLEVEPSD*IENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG'

export function MaskedPrediction() {
  const [sequence, setSequence] = useState(DEFAULT_SEQUENCE)
  const [predictions, setPredictions] = useState<Prediction[] | null>(null)
  const [time, setTime] = useState<number | null>(null)
  const [error, setError] = useState<string | null>(null)

  const handlePredict = () => {
    const seq = sequence.trim().toUpperCase()
    if (!seq || !seq.includes('*')) {
      setError('Please include at least one * (mask) in your sequence')
      return
    }

    setError(null)
    try {
      const start = performance.now()
      const result = predictMasked(seq)
      const elapsed = performance.now() - start

      setPredictions(result.predictions)
      setTime(elapsed)
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Prediction failed')
    }
  }

  return (
    <div className="space-y-6">
      <Card>
        <CardHeader>
          <CardTitle>Sequence with Mask(s)</CardTitle>
          <CardDescription>
            Use * to mark positions for prediction. The model predicts what amino acid fits at each masked position.
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-4">
          <Input
            value={sequence}
            onChange={(e) => setSequence(e.target.value)}
            placeholder="MKT*Y"
            className="font-mono"
          />
          <p className="text-sm text-muted-foreground">
            Original: MQIF<strong className="text-primary">V</strong>KTLTGKTITLEVEPSD<strong className="text-primary">T</strong>IENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG (positions 5=V, 21=T)
          </p>
          <Button onClick={handlePredict}>Predict Masked</Button>
          {error && <p className="text-sm text-destructive">{error}</p>}
        </CardContent>
      </Card>

      {predictions && predictions.length > 0 && (
        <Card>
          <CardHeader>
            <CardTitle>Predictions</CardTitle>
            <CardDescription>
              {predictions.length} masked position{predictions.length > 1 ? 's' : ''} • {time?.toFixed(1)}ms
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-4">
            {predictions.map((pred, i) => (
              <div key={i} className="space-y-2">
                <div className="text-sm text-muted-foreground">
                  Position {pred.position}: Predicted <strong className="text-foreground">{pred.token}</strong>
                </div>
                <div className="flex items-center gap-3">
                  <span className="text-2xl font-bold text-primary w-8 text-center">
                    {pred.token}
                  </span>
                  <div className="flex-1 h-5 bg-secondary rounded overflow-hidden">
                    <div
                      className="h-full bg-primary transition-all"
                      style={{ width: `${pred.probability * 100}%` }}
                    />
                  </div>
                  <span className="font-mono text-sm w-16 text-right">
                    {(pred.probability * 100).toFixed(1)}%
                  </span>
                </div>
              </div>
            ))}
          </CardContent>
        </Card>
      )}
    </div>
  )
}
